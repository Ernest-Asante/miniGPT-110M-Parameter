"""Supervised fine-tuning on the local Nemotron Chat v3 sample."""

import argparse
import json
import math
import time

import torch
from tokenizers import Tokenizer

import config
from data import read_manifest, tokenizer_hash
from generate import generate
from model import MiniGPT, count_parameters
from train import (
    _format_ids,
    _install_stop_handler,
    atomic_save,
    autocast_context,
    build_optimizers,
    model_state,
    resolve_autocast_dtype,
    select_device,
    wsd_lr,
)


def read_examples(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source]


def batch(example, device):
    ids = torch.tensor(example["input_ids"], dtype=torch.long)
    labels = torch.tensor(example["labels"], dtype=torch.long)
    return ids[:-1].unsqueeze(0).to(device), labels[1:].unsqueeze(0).to(device)


@torch.inference_mode()
def evaluate(model, examples, device, amp_dtype):
    was_training = model.training
    model.eval()
    total, tokens = 0.0, 0
    for example in examples[:config.SFT_EVAL_EXAMPLES]:
        x, y = batch(example, device)
        with autocast_context(device, amp_dtype):
            _, loss = model(x, y)
        count = int((y != -100).sum().item())
        total += loss.item() * count
        tokens += count
    model.train(was_training)
    return total / max(1, tokens)


def save_sft_resume(model, optimizers, optimizer_type, fingerprint, step, val_loss):
    state = model_state(model, fingerprint, step, val_loss)
    state["optimizer_type"] = optimizer_type
    state["optimizer_state_dict"] = [opt.state_dict() for opt in optimizers]
    atomic_save(state, config.SFT_CHECKPOINT_PATH)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", choices=("auto", "mps", "cpu", "cuda"), default="auto")
    parser.add_argument("--precision", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    parser.add_argument("--optimizer", choices=("adamw", "muon"), default="adamw")
    args = parser.parse_args()
    if not args.resume and (config.SFT_CHECKPOINT_PATH.exists() or config.BEST_SFT_MODEL_PATH.exists()):
        raise RuntimeError("An SFT checkpoint already exists. Use --resume or move it first.")
    torch.manual_seed(config.SEED + 404)
    device = select_device(args.device)
    amp_dtype = resolve_autocast_dtype(device, args.precision)
    use_scaler = device.type == "cuda" and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda") if use_scaler else None

    manifest = read_manifest(config.SFT_MANIFEST_PATH)
    fingerprint = manifest["fingerprint"]
    if (manifest["config_fingerprint"] != config.sft_data_fingerprint()
            or fingerprint["tokenizer_sha256"] != tokenizer_hash()):
        raise RuntimeError("SFT cache settings or tokenizer have changed.")
    train = read_examples(config.SFT_TRAIN_PATH)
    val = read_examples(config.SFT_VALIDATION_PATH)
    if not train or not val:
        raise RuntimeError("SFT train and validation sets must be nonempty.")
    tokenizer = Tokenizer.from_file(str(config.TOKENIZER_PATH))
    assistant_end_id = tokenizer.token_to_id(config.ROLE_TOKENS["assistant"][1])
    model = MiniGPT()
    if count_parameters(model) != config.EXPECTED_PARAMETER_COUNT:
        raise RuntimeError("Unexpected parameter count.")
    if args.resume:
        checkpoint = torch.load(config.SFT_CHECKPOINT_PATH, map_location="cpu", weights_only=True)
        if checkpoint["data_fingerprint"] != fingerprint:
            raise RuntimeError("SFT checkpoint data differs.")
        if checkpoint.get("optimizer_type") != args.optimizer:
            raise RuntimeError(
                f"SFT checkpoint uses optimizer {checkpoint.get('optimizer_type')!r}, not {args.optimizer!r}."
            )
    else:
        checkpoint = torch.load(config.BEST_MODEL_PATH, map_location="cpu", weights_only=True)
        if checkpoint["data_fingerprint"]["tokenizer_sha256"] != fingerprint["tokenizer_sha256"]:
            raise RuntimeError("Base model tokenizer differs from SFT data.")
    if checkpoint["model_config"] != config.model_config_dict():
        raise RuntimeError("Checkpoint architecture differs.")
    model.load_state_dict(checkpoint["model_state_dict"])
    start, best = (int(checkpoint["step"]), float(checkpoint["val_loss"])) if args.resume else (0, float("inf"))
    optimizer_state = checkpoint.get("optimizer_state_dict") if args.resume else None
    del checkpoint
    model.to(device)
    optimizers = build_optimizers(
        model, lr=config.SFT_LEARNING_RATE, weight_decay=config.SFT_WEIGHT_DECAY,
        optimizer_type=args.optimizer,
    )
    if optimizer_state is not None:
        for opt, state in zip(optimizers, optimizer_state):
            opt.load_state_dict(state)
        del optimizer_state

    per_epoch = math.ceil(len(train) / config.SFT_GRAD_ACCUMULATION_STEPS)
    total = per_epoch * config.SFT_EPOCHS
    dtype_label = "fp32" if amp_dtype is None else str(amp_dtype).removeprefix("torch.")
    print(
        f"Device {device} | precision {dtype_label} | optimizer {args.optimizer} "
        f"| {len(train):,} train | {len(val):,} validation | {total:,} updates",
        flush=True,
    )
    started = time.time()
    model.train()
    running, count = None, 0
    last_train_loss = None
    current_epoch, order = -1, None
    stop = _install_stop_handler()
    for step in range(start, total):
        epoch, local = divmod(step, per_epoch)
        if epoch != current_epoch:
            order = torch.randperm(len(train), generator=torch.Generator().manual_seed(config.SEED + 500 + epoch))
            current_epoch = epoch
        indices = order[local * config.SFT_GRAD_ACCUMULATION_STEPS:
                        (local + 1) * config.SFT_GRAD_ACCUMULATION_STEPS].tolist()
        lr = wsd_lr(
            step, total, config.SFT_LEARNING_RATE,
            config.SFT_WARMUP_FRACTION, config.SFT_DECAY_FRACTION, config.SFT_MIN_LR_RATIO,
        )
        for opt in optimizers:
            for group in opt.param_groups:
                group["lr"] = lr
            opt.zero_grad(set_to_none=True)
        group_loss = None
        for index in indices:
            x, y = batch(train[index], device)
            with autocast_context(device, amp_dtype):
                _, loss = model(x, y)
            scaled = loss / len(indices)
            if scaler is not None:
                scaler.scale(scaled).backward()
            else:
                scaled.backward()
            group_loss = loss.detach() if group_loss is None else group_loss + loss.detach()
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
        running = group_loss if running is None else running + group_loss
        count += len(indices)
        completed = step + 1
        if completed % config.SFT_LOG_INTERVAL == 0 or completed == total:
            last_train_loss = (running / count).item()
            print(
                f"epoch {epoch + 1}/{config.SFT_EPOCHS} | step {completed:,}/{total:,} "
                f"| train loss {last_train_loss:.3f} | lr {lr:.2e} "
                f"| {(time.time() - started) / 60:.1f} min",
                flush=True,
            )
            running, count = None, 0
        else:
            last_train_loss = (running / count).item()
        if completed % config.SFT_EVAL_INTERVAL == 0 or completed % per_epoch == 0 or completed == total:
            value = evaluate(model, val, device, amp_dtype)
            model.eval()
            example = val[0]
            response, prompt_ids, gen_ids = generate(
                model, tokenizer, example["prompt"], device,
                max_new_tokens=config.SFT_PREVIEW_MAX_NEW_TOKENS, temperature=0,
                stop_token_ids=(assistant_end_id,), return_ids=True,
            )
            model.train()
            print(
                f"=== SFT TEST @ epoch {epoch + 1}/{config.SFT_EPOCHS} step {completed:,}/{total:,} | "
                f"train_loss {last_train_loss:.3f} | val_loss {value:.3f} | lr {lr:.2e} ===\n"
                f"prompt_tokens    | {_format_ids(prompt_ids)}\n"
                f"question         | {example['question'][:120]!r}\n"
                f"reference        | {example['reference'][:120]!r}\n"
                f"generated_tokens | {_format_ids(gen_ids)}\n"
                f"generated        | {response[:120]!r}",
                flush=True,
            )
            if value < best:
                best = value
                atomic_save(model_state(model, fingerprint, completed, best), config.BEST_SFT_MODEL_PATH)
            save_sft_resume(model, optimizers, args.optimizer, fingerprint, completed, best)
        if stop["requested"]:
            if completed % config.SFT_EVAL_INTERVAL != 0 and completed % per_epoch != 0 and completed != total:
                save_sft_resume(model, optimizers, args.optimizer, fingerprint, completed, best)
            print(
                f"Saved SFT resume checkpoint at step {completed:,}. "
                "Resume with: python finetune.py --resume",
                flush=True,
            )
            return
    print(f"Fine-tuning complete. Best validation loss {best:.3f}.", flush=True)


if __name__ == "__main__":
    main()
