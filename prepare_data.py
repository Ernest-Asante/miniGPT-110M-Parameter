"""Download and prepare data. This command never starts model training."""

import argparse

from data import prepare_base
from sft_data import download_chat, prepare_sft


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--base-only", action="store_true")
    mode.add_argument("--chat-only", action="store_true", help="download raw Chat v3 sample only")
    mode.add_argument("--sft-only", action="store_true", help="encode Chat v3 using the base tokenizer")
    parser.add_argument("--force-base", action="store_true")
    parser.add_argument("--force-chat", action="store_true")
    parser.add_argument("--force-sft", action="store_true")
    args = parser.parse_args()
    if args.chat_only:
        download_chat(force=args.force_chat)
        return
    if not args.sft_only:
        prepare_base(force=args.force_base)
    if not args.base_only:
        if args.force_chat:
            download_chat(force=True)
        prepare_sft(force=args.force_sft or args.force_chat)


if __name__ == "__main__":
    main()
