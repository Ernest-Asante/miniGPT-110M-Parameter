"""Sample text from a trained MiniGPT base or instruction-tuned model."""

import argparse

import torch
from tokenizers import Tokenizer

import config
from model import MiniGPT


def select_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested, but this PyTorch build cannot use Apple MPS.")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but CUDA is not available.")
    return torch.device(requested)


def load_model(device: torch.device, use_sft: bool = False) -> tuple[MiniGPT, Tokenizer]:
    model_path = config.BEST_SFT_MODEL_PATH if use_sft else config.BEST_MODEL_PATH
    if not config.TOKENIZER_PATH.exists() or not model_path.exists():
        raise FileNotFoundError(
            "Tokenizer or requested model is missing. Prepare data, train the base model, "
            "and run SFT before using --sft."
        )
    tokenizer = Tokenizer.from_file(str(config.TOKENIZER_PATH))
    if tokenizer.get_vocab_size() != config.MODEL.vocab_size:
        raise RuntimeError("Tokenizer vocabulary does not match config.py.")

    checkpoint = torch.load(
        model_path,
        map_location=device,
        weights_only=True,
    )
    if checkpoint.get("model_config") != config.model_config_dict():
        raise RuntimeError("Saved model architecture differs from config.py.")
    model = MiniGPT().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, tokenizer


def _sample_next_id(next_logits: torch.Tensor, temperature: float, top_k: int) -> int:
    if temperature == 0:
        return int(next_logits.argmax(dim=-1).item())
    scaled = next_logits / temperature
    if 0 < top_k < scaled.size(-1):
        values, _ = torch.topk(scaled, top_k)
        scaled = scaled.masked_fill(scaled < values[:, [-1]], float("-inf"))
    probabilities = torch.softmax(scaled, dim=-1)
    return int(torch.multinomial(probabilities, num_samples=1).item())


@torch.inference_mode()
def generate(
    model: MiniGPT,
    tokenizer: Tokenizer,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 120,
    temperature: float = 0.8,
    top_k: int = 40,
    stop_token_ids: tuple[int, ...] = (),
    return_ids: bool = False,
) -> str | tuple[str, list[int], list[int]]:
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive.")
    if temperature < 0:
        raise ValueError("temperature cannot be negative.")
    bos_id = tokenizer.token_to_id(config.BOS_TOKEN)
    eos_id = tokenizer.token_to_id(config.EOS_TOKEN)
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    input_ids = [bos_id, *prompt_ids][-config.MODEL.context_length :]
    generated_ids: list[int] = []
    stop_set = {eos_id, *stop_token_ids}

    context = torch.tensor([input_ids], dtype=torch.long, device=device)
    logits, _, caches = model(context, return_cache=True, logits_to_keep=1)
    next_id = _sample_next_id(logits[:, -1, :], temperature, top_k)

    while len(generated_ids) < max_new_tokens:
        if next_id in stop_set:
            break
        input_ids.append(next_id)
        generated_ids.append(next_id)
        if len(generated_ids) >= max_new_tokens:
            break

        cache_len = caches[0][0].size(2)
        if cache_len >= config.MODEL.context_length:
            window = torch.tensor(
                [input_ids[-config.MODEL.context_length :]],
                dtype=torch.long,
                device=device,
            )
            logits, _, caches = model(window, return_cache=True, logits_to_keep=1)
        else:
            step_input = torch.tensor([[next_id]], dtype=torch.long, device=device)
            logits, _, caches = model(
                step_input, past_key_values=caches, return_cache=True, logits_to_keep=1
            )
        next_id = _sample_next_id(logits[:, -1, :], temperature, top_k)

    text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    if return_ids:
        return text, input_ids[: len(input_ids) - len(generated_ids)], generated_ids
    return text


def format_chat_prompt(messages: list[tuple[str, str]]) -> str:
    parts = []
    for role, content in messages:
        start, end = config.ROLE_TOKENS[role]
        parts.append(f"{start}{content}{end}")
    parts.append(config.ROLE_TOKENS["assistant"][0])
    return "".join(parts)


def interactive_chat(
    model: MiniGPT,
    tokenizer: Tokenizer,
    device: torch.device,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
) -> None:
    assistant_end_id = tokenizer.token_to_id(config.ROLE_TOKENS["assistant"][1])
    system_prompt = config.CHAT_SYSTEM_PROMPT
    print("Chat mode. Each question starts fresh. Type exit to quit.")
    while True:
        user_text = input("You: ").strip()
        if user_text.lower() == "exit":
            break
        if not user_text:
            continue
        response = generate(
            model,
            tokenizer,
            format_chat_prompt([("system", system_prompt), ("user", user_text)]),
            device,
            max_new_tokens,
            temperature,
            top_k,
            stop_token_ids=(assistant_end_id,) if assistant_end_id is not None else (),
        ).strip()
        print(f"\nAssistant: {response}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", help="text to continue; omit for interactive mode")
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--sft", action="store_true", help="load the instruction-tuned checkpoint")
    parser.add_argument(
        "--chat",
        action="store_true",
        help="start an interactive chat session (each question starts fresh; requires --sft)",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "mps", "cpu", "cuda"),
        default="auto",
        help="auto prefers Apple MPS when available, then CUDA, then CPU",
    )
    args = parser.parse_args()

    if args.chat and not args.sft:
        parser.error("--chat requires --sft; run SFT training first.")
    device = select_device(args.device)
    model, tokenizer = load_model(device, use_sft=args.sft)
    stage = "instruction-tuned" if args.sft else "base"
    print(f"Loaded {config.EXPECTED_PARAMETER_COUNT:,}-parameter {stage} model on {device}.")
    if args.chat:
        interactive_chat(
            model,
            tokenizer,
            device,
            args.max_new_tokens,
            args.temperature,
            args.top_k,
        )
        return
    if args.prompt is not None:
        print(
            generate(
                model,
                tokenizer,
                args.prompt,
                device,
                args.max_new_tokens,
                args.temperature,
                args.top_k,
            )
        )
        return

    print("Base model text continuation; type exit to quit.")
    while True:
        prompt = input("Prompt: ").strip()
        if prompt.lower() == "exit":
            break
        if prompt:
            print(
                generate(
                    model,
                    tokenizer,
                    prompt,
                    device,
                    args.max_new_tokens,
                    args.temperature,
                    args.top_k,
                )
            )


if __name__ == "__main__":
    main()
