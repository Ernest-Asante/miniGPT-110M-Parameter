"""Pretrain MiniGPT on the local, token-counted FineWeb-Edu cache."""

import argparse
from contextlib import nullcontext
import math
import os
import random
import signal
import time

import torch
from tokenizers import Tokenizer

import config
from data import batch_at, get_batch, get_validation_example, load_tokenized_data
from generate import generate
from model import MiniGPT, count_parameters


def select_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = (
            "mps" if torch.backends.mps.is_available() else
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable in this PyTorch installation.")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this PyTorch installation.")
    return torch.device(requested)


def resolve_autocast_dtype(device: torch.device, requested: str) -> torch.dtype | None:
    if requested == "fp32":
        return None
    if requested == "bf16":
        return torch.bfloat16
    if requested == "fp16":
        return torch.float16
    if device.type == "cpu":
        return None
    try:
        probe = torch.zeros(2, 2, device=device)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            _ = probe @ probe
        return torch.bfloat16
    except Exception:
        return None


def autocast_context(device: torch.device, dtype: torch.dtype | None):
    if dtype is None:
        return nullcontext()
    return torch.autocast(device.type, dtype=dtype)


def wsd_lr(
    step: int,
    total: int,
    peak: float,
    warmup_fraction: float,
    decay_fraction: float,
    minimum: float,
) -> float:
    """Warmup-Stable-Decay schedule with linear warmup and cosine decay tail."""
    warmup = max(1, int(total * warmup_fraction))
    if step < warmup:
        return peak * (step + 1) / warmup
    decay = max(1, int(total * decay_fraction))
    stable_end = max(warmup, total - decay)
    if step < stable_end:
        return peak
    progress = min(1.0, (step - stable_end) / max(1, total - stable_end))
    return peak * (minimum + (1.0 - minimum) * 0.5 * (1.0 + math.cos(math.pi * progress)))


def build_optimizers(
    model: MiniGPT,
    lr: float,
    weight_decay: float,
    optimizer_type: str = "muon",
    betas: tuple[float, float] = (0.9, 0.95),
) -> list[torch.optim.Optimizer]:
    """Build Muon+AdamW or properly weight-decay-grouped AdamW (no decay on norms/embeddings)."""
    hidden_2d = []
    no_decay = []
    embed_weight = model.token_embedding.weight
    for param in model.parameters():
        if not param.requires_grad:
            continue
        if param.ndim == 2 and param is not embed_weight:
            hidden_2d.append(param)
        else:
            no_decay.append(param)
    if optimizer_type == "muon":
        if not hasattr(torch.optim, "Muon"):
            raise RuntimeError("torch.optim.Muon requires PyTorch >= 2.9; pass --optimizer adamw.")
        muon = torch.optim.Muon(
            hidden_2d,
            lr=lr,
            weight_decay=weight_decay,
            momentum=0.95,
            adjust_lr_fn="match_rms_adamw",
        )
        adamw = torch.optim.AdamW(no_decay, lr=lr, betas=betas, weight_decay=0.0)
        return [muon, adamw]
    groups = []
    if hidden_2d:
        groups.append({"params": hidden_2d, "weight_decay": weight_decay})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return [torch.optim.AdamW(groups, lr=lr, betas=betas)]


def atomic_save(state, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temp)
    os.replace(temp, path)


def model_state(model, fingerprint, step, val_loss):
    return {
        "step": step,
        "val_loss": val_loss,
        "model_config": config.model_config_dict(),
        "data_fingerprint": fingerprint,
        "model_state_dict": model.state_dict(),
    }


def save_resume(model, optimizers, optimizer_type, fingerprint, step, val_loss):
    state = model_state(model, fingerprint, step, val_loss)
    state["optimizer_type"] = optimizer_type
    state["optimizer_state_dict"] = [opt.state_dict() for opt in optimizers]
    atomic_save(state, config.CHECKPOINT_PATH)


@torch.inference_mode()
def validation_loss(model, data, device, dtype, bos_id: int, eos_id: int) -> float:
    was_training = model.training
    model.eval()
    rng = torch.Generator(device="cpu").manual_seed(config.SEED + 20)
    losses = []
    for _ in range(config.EVAL_BATCHES):
        x, y = get_batch(data, 1, config.MODEL.context_length, device, rng)
        y = y.masked_fill(x == eos_id, -100)
        with autocast_context(device, dtype):
            _, loss = model(x, y, bos_token_id=bos_id)
        losses.append(loss.item())
    model.train(was_training)
    return sum(losses) / len(losses)


def _install_stop_handler():
    stop = {"requested": False}

    def _handler(signum, frame):
        if stop["requested"]:
            raise KeyboardInterrupt
        stop["requested"] = True
        print("\nStop requested; saving resume checkpoint after this step...", flush=True)

    signal.signal(signal.SIGINT, _handler)
    signal.signal(signal.SIGTERM, _handler)
    return stop


def _format_ids(ids: list[int], limit: int = 24) -> str:
    if len(ids) <= limit:
        return str(ids)
    return f"{ids[:limit]}... ({len(ids)} tokens)"


def _validation_preview_example(data, tokenizer, completed_steps: int) -> tuple[str, str]:
    """Rotate through distinct validation regions every 500 optimizer steps."""
    preview_span = 100_000
    last_start = max(0, data.numel() - preview_span)
    slots = max(1, last_start // preview_span + 1)
    slot = (completed_steps // 500) % slots
    offset = slot * preview_span
    return get_validation_example(data[offset:], tokenizer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", choices=("auto", "mps", "cpu", "cuda"), default="auto")
    parser.add_argument("--precision", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    parser.add_argument("--optimizer", choices=("muon", "adamw"), default="muon")
    args = parser.parse_args()
    if not args.resume and (config.CHECKPOINT_PATH.exists() or config.BEST_MODEL_PATH.exists()):
        raise RuntimeError("A checkpoint already exists. Use --resume or move it before a new run.")
    random.seed(config.SEED)
    torch.manual_seed(config.SEED)
    device = select_device(args.device)
    amp_dtype = resolve_autocast_dtype(device, args.precision)
    use_scaler = device.type == "cuda" and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda") if use_scaler else None

    train, val, manifest = load_tokenized_data()
    if train.numel() != config.BASE_TRAIN_TOKENS:
        raise RuntimeError("Unexpected number of training tokens.")
    tokenizer = Tokenizer.from_file(str(config.TOKENIZER_PATH))
    bos_id = tokenizer.token_to_id(config.BOS_TOKEN)
    eos_id = tokenizer.token_to_id(config.EOS_TOKEN)
    if bos_id is None or eos_id is None:
        raise RuntimeError("Tokenizer is missing BOS/EOS markers.")
    fingerprint = manifest["fingerprint"]

    model = MiniGPT()
    count = count_parameters(model)
    if count != config.EXPECTED_PARAMETER_COUNT:
        raise RuntimeError(f"Model has {count:,} parameters, expected {config.EXPECTED_PARAMETER_COUNT:,}.")
    resume = None
    step, best = 0, float("inf")
    if args.resume:
        resume = torch.load(config.CHECKPOINT_PATH, map_location="cpu", weights_only=True)
        if resume["model_config"] != config.model_config_dict() or resume["data_fingerprint"] != fingerprint:
            raise RuntimeError("Checkpoint architecture or data differs from this run.")
        if resume.get("optimizer_type") != args.optimizer:
            raise RuntimeError(
                f"Checkpoint uses optimizer {resume.get('optimizer_type')!r}, not {args.optimizer!r}."
            )
        model.load_state_dict(resume["model_state_dict"])
        step, best = int(resume["step"]), float(resume["val_loss"])
    model.to(device)
    optimizers = build_optimizers(
        model, lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY, optimizer_type=args.optimizer
    )
    if resume is not None:
        for opt, state in zip(optimizers, resume["optimizer_state_dict"]):
            opt.load_state_dict(state)
        del resume

    order = torch.randperm(config.TRAIN_BLOCKS, generator=torch.Generator().manual_seed(config.SEED))
    blocks_per_step = config.MICRO_BATCH_SIZE * config.GRAD_ACCUMULATION_STEPS
    dtype_label = "fp32" if amp_dtype is None else str(amp_dtype).removeprefix("torch.")
    print(
        f"Device {device} | precision {dtype_label} | optimizer {args.optimizer} "
        f"| parameters {count:,} | {config.MAX_STEPS:,} updates "
        f"| batch {config.EFFECTIVE_BATCH_TOKENS:,} tok/step",
        flush=True,
    )
    print(f"Training tokens {train.numel():,} | validation tokens {val.numel():,}", flush=True)
    started = time.time()
    running_loss = None
    running_steps = 0
    stop = _install_stop_handler()
    model.train()
    for update in range(step, config.MAX_STEPS):
        lr = wsd_lr(
            update, config.MAX_STEPS, config.LEARNING_RATE,
            config.WARMUP_FRACTION, config.DECAY_FRACTION, config.MIN_LR_RATIO,
        )
        for opt in optimizers:
            for group in opt.param_groups:
                group["lr"] = lr
            opt.zero_grad(set_to_none=True)
        blocks = order[update * blocks_per_step:(update + 1) * blocks_per_step]
        micros = math.ceil(len(blocks) / config.MICRO_BATCH_SIZE)
        step_loss = None
        for index in range(0, len(blocks), config.MICRO_BATCH_SIZE):
            starts = blocks[index:index + config.MICRO_BATCH_SIZE] * config.MODEL.context_length
            x, y = batch_at(train, starts, config.MODEL.context_length, device)
            y = y.masked_fill(x == eos_id, -100)
            with autocast_context(device, amp_dtype):
                _, loss = model(x, y, bos_token_id=bos_id)
            scaled = loss / micros
            if scaler is not None:
                scaler.scale(scaled).backward()
            else:
                scaled.backward()
            step_loss = scaled.detach() if step_loss is None else step_loss + scaled.detach()
        if scaler is not None:
            for opt in optimizers:
                scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRADIENT_CLIP)
        for opt in optimizers:
            if scaler is not None:
                scaler.step(opt)
            else:
                opt.step()
        if scaler is not None:
            scaler.update()
        running_loss = step_loss if running_loss is None else running_loss + step_loss
        running_steps += 1
        completed = update + 1
        if completed % config.EVAL_INTERVAL == 0 or completed == config.MAX_STEPS:
            last_train_loss = (running_loss / running_steps).item()
            running_loss, running_steps = None, 0
            loss_value = validation_loss(model, val, device, amp_dtype, bos_id, eos_id)
            prompt, reference = _validation_preview_example(val, tokenizer, completed)
            prompt_number = completed // 500 + 1
            model.eval()
            preview, prompt_ids, gen_ids = generate(
                model, tokenizer, prompt, device,
                max_new_tokens=32, temperature=0, return_ids=True,
            )
            model.train()
            elapsed = time.time() - started
            print(
                f"\n{'=' * 72}\n"
                f"VALIDATION PREVIEW | step {completed:,}/{config.MAX_STEPS:,} | "
                f"prompt {prompt_number}\n"
                f"train loss: {last_train_loss:.4f} | validation loss: {loss_value:.4f} | "
                f"learning rate: {lr:.2e} | elapsed: {elapsed:.1f}s\n"
                f"{'-' * 72}\n\n"
                f"Prompt:\n{prompt}\n\n"
                f"Reference continuation:\n{reference}\n\n"
                f"Model response:\n{preview}\n\n"
                f"Token IDs: prompt {_format_ids(prompt_ids)} | "
                f"response {_format_ids(gen_ids)}\n"
                f"{'=' * 72}\n",
                flush=True,
            )
            if loss_value < best:
                best = loss_value
                atomic_save(model_state(model, fingerprint, completed, best), config.BEST_MODEL_PATH)
            save_resume(model, optimizers, args.optimizer, fingerprint, completed, best)
        if stop["requested"]:
            if completed % config.EVAL_INTERVAL != 0 and completed != config.MAX_STEPS:
                save_resume(model, optimizers, args.optimizer, fingerprint, completed, best)
            print(
                f"Saved resume checkpoint at step {completed:,}. "
                "Resume with: python train.py --resume",
                flush=True,
            )
            return
    print(f"Pretraining complete. Best validation loss {best:.4f}.", flush=True)


if __name__ == "__main__":
    main()
