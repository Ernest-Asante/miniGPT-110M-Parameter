"""Download bounded Chat v3 examples and encode all assistant turns for SFT."""

import hashlib
import json
import os

import config
from data import read_manifest, tokenizer_hash


def _normalise(row):
    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        return None
    cleaned = []
    for message in messages:
        if not isinstance(message, dict):
            return None
        role, content = message.get("role"), message.get("content")
        if role == "system" and (content is None or (isinstance(content, str) and not content.strip())):
            continue
        if role not in config.ROLE_TOKENS or not isinstance(content, str) or not content.strip():
            return None
        cleaned.append({"role": role, "content": content.strip()})
    if not cleaned or cleaned[-1]["role"] != "assistant":
        return None
    if not any(m["role"] == "user" for m in cleaned[:-1]):
        return None
    turns = (row.get("metadata") or {}).get("train_turns")
    if isinstance(turns, list) and (not turns or not turns[-1]):
        return None
    if sum(len(m["content"]) for m in cleaned) > config.CHAT_MAX_CHARS:
        return None
    return cleaned


def download_chat(force=False):
    config.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    if config.CHAT_SOURCE_PATH.exists() and config.CHAT_SOURCE_MANIFEST_PATH.exists() and not force:
        manifest = read_manifest(config.CHAT_SOURCE_MANIFEST_PATH)
        if manifest["config_fingerprint"] != config.sft_data_fingerprint():
            raise RuntimeError("Chat source settings changed. Use --force-chat.")
        if config.CHAT_SOURCE_PATH.stat().st_size != manifest["bytes"]:
            raise RuntimeError("Chat source file is incomplete. Use --force-chat.")
        print("Using the local Chat v3 source sample.")
        return manifest

    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    source = f"datasets/{config.CHAT_DATASET}@{config.CHAT_REVISION}/{config.CHAT_FILE}"
    temp = config.CHAT_SOURCE_PATH.with_suffix(".jsonl.tmp")
    manifest_temp = config.CHAT_SOURCE_MANIFEST_PATH.with_suffix(".json.tmp")
    count = 0
    seen = set()
    try:
        with fs.open(source, "rb", block_size=4 * 1024 * 1024) as inp, \
                temp.open("w", encoding="utf-8") as out:
            if config.CHAT_STREAM_OFFSET > 0:
                inp.seek(config.CHAT_STREAM_OFFSET)
                inp.readline()
            for raw_line in inp:
                row = json.loads(raw_line.decode("utf-8"))
                messages = _normalise(row)
                if messages is None:
                    continue
                key = hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).digest()
                if key in seen:
                    continue
                seen.add(key)
                out.write(json.dumps({"uuid": row.get("uuid"), "messages": messages},
                                     ensure_ascii=False) + "\n")
                count += 1
                if count % 5000 == 0:
                    print(f"Downloaded {count:,} usable Chat v3 conversations.", flush=True)
                if count == config.CHAT_SOURCE_EXAMPLES:
                    break
        if count != config.CHAT_SOURCE_EXAMPLES:
            raise RuntimeError(f"Chat stream ended after {count:,} usable examples.")
        manifest = {
            "config_fingerprint": config.sft_data_fingerprint(),
            "examples": count, "bytes": temp.stat().st_size,
        }
        manifest_temp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        os.replace(temp, config.CHAT_SOURCE_PATH)
        os.replace(manifest_temp, config.CHAT_SOURCE_MANIFEST_PATH)
        return manifest
    finally:
        temp.unlink(missing_ok=True)
        manifest_temp.unlink(missing_ok=True)


def encode_conversation(messages, tokenizer):
    if messages[0]["role"] != "system":
        messages = [{"role": "system", "content": config.CHAT_SYSTEM_PROMPT}, *messages]
    ids = [tokenizer.token_to_id(config.BOS_TOKEN)]
    labels = [-100]
    for index, message in enumerate(messages):
        role = message["role"]
        start, end = config.ROLE_TOKENS[role]
        start_id, end_id = tokenizer.token_to_id(start), tokenizer.token_to_id(end)
        content = tokenizer.encode(message["content"], add_special_tokens=False).ids
        segment = [start_id, *content, end_id]
        ids.extend(segment)
        # Train on every assistant turn; system and user turns remain context.
        labels.extend(segment if role == "assistant" else [-100] * len(segment))
    if len(ids) > config.MODEL.context_length + 1 or len(ids) < 3:
        return None
    prompt = "".join(
        config.ROLE_TOKENS[m["role"]][0] + m["content"] + config.ROLE_TOKENS[m["role"]][1]
        for m in messages[:-1]
    ) + config.ROLE_TOKENS["assistant"][0]
    question = next(m["content"] for m in reversed(messages[:-1]) if m["role"] == "user")
    return {"task": "chat", "input_ids": ids, "labels": labels, "prompt": prompt,
            "question": question, "reference": messages[-1]["content"]}


def prepare_sft(force=False):
    config.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    if all(p.exists() for p in (config.SFT_TRAIN_PATH, config.SFT_VALIDATION_PATH,
                                config.SFT_MANIFEST_PATH)) and not force:
        manifest = read_manifest(config.SFT_MANIFEST_PATH)
        if (manifest["config_fingerprint"] != config.sft_data_fingerprint()
                or manifest["fingerprint"]["tokenizer_sha256"] != tokenizer_hash()):
            raise RuntimeError("SFT cache settings changed. Use --force-sft.")
        print("Using the local Chat v3 token cache.")
        return manifest
    if not config.TOKENIZER_PATH.exists():
        raise FileNotFoundError("Prepare the base cache and tokenizer first.")
    download_chat()
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(config.TOKENIZER_PATH))
    train_tmp = config.SFT_TRAIN_PATH.with_suffix(".jsonl.tmp")
    val_tmp = config.SFT_VALIDATION_PATH.with_suffix(".jsonl.tmp")
    manifest_tmp = config.SFT_MANIFEST_PATH.with_suffix(".json.tmp")
    train_count = val_count = skipped_len = 0
    try:
        with config.CHAT_SOURCE_PATH.open(encoding="utf-8") as source, \
                train_tmp.open("w", encoding="utf-8") as train, \
                val_tmp.open("w", encoding="utf-8") as val:
            for line in source:
                row = json.loads(line)
                record = encode_conversation(row["messages"], tokenizer)
                if record is None:
                    skipped_len += 1
                    continue
                if val_count < config.CHAT_VALIDATION_EXAMPLES:
                    val.write(json.dumps(record) + "\n")
                    val_count += 1
                elif train_count < config.CHAT_TRAIN_EXAMPLES:
                    train.write(json.dumps(record) + "\n")
                    train_count += 1
                else:
                    break
        if (train_count, val_count) != (config.CHAT_TRAIN_EXAMPLES, config.CHAT_VALIDATION_EXAMPLES):
            raise RuntimeError(
                f"Only {train_count:,} train and {val_count:,} validation examples fit "
                f"({skipped_len:,} skipped for length > {config.MODEL.context_length + 1}). "
                "Increase CHAT_SOURCE_EXAMPLES or adjust the requested counts."
            )
        fingerprint = {**config.sft_data_fingerprint(), "tokenizer_sha256": tokenizer_hash()}
        manifest = {"config_fingerprint": config.sft_data_fingerprint(),
                    "fingerprint": fingerprint, "train_examples": train_count,
                    "validation_examples": val_count, "skipped_too_long": skipped_len}
        manifest_tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        os.replace(train_tmp, config.SFT_TRAIN_PATH)
        os.replace(val_tmp, config.SFT_VALIDATION_PATH)
        os.replace(manifest_tmp, config.SFT_MANIFEST_PATH)
        print(
            f"Prepared {train_count:,} train and {val_count:,} validation chats "
            f"({skipped_len:,} skipped for length).",
            flush=True,
        )
        return manifest
    finally:
        for path in (train_tmp, val_tmp, manifest_tmp):
            path.unlink(missing_ok=True)
