"""Stream a bounded FineWeb-Edu sample into a local, token-counted cache."""

from array import array
from itertools import chain, islice
import hashlib
import json
import os
import random
import sys

import torch

import config


def tokenizer_hash():
    digest = hashlib.sha256()
    with config.TOKENIZER_PATH.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _documents():
    from datasets import load_dataset

    local_files = sorted((config.BASE_LOCAL_DIR / config.BASE_SUBSET).glob("*.parquet"))
    if local_files:
        sources = [str(path) for path in local_files]
    else:
        from huggingface_hub import HfApi

        api = HfApi()
        files = [
            name for name in api.list_repo_files(
                config.BASE_DATASET, repo_type="dataset", revision=config.BASE_REVISION
            )
            if name.startswith(config.BASE_SUBSET + "/") and name.endswith(".parquet")
        ]
        if not files:
            raise RuntimeError("No parquet files found for the configured FineWeb-Edu subset.")
        sources = [
            f"hf://datasets/{config.BASE_DATASET}@{config.BASE_REVISION}/{name}"
            for name in files
        ]
    random.Random(config.SEED).shuffle(sources)
    stream = load_dataset(
        "parquet", data_files={"train": sources}, split="train",
        streaming=True, columns=["text", "id"],
    )
    rng = random.Random(config.SEED + 1)
    seen = set()
    for row in stream:
        text = row.get("text")
        if not isinstance(text, str):
            continue
        text = text.strip()[:config.MAX_DOCUMENT_CHARS]
        if not text:
            continue
        key = hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()
        if key in seen:
            continue
        seen.add(key)
        yield rng.random() < config.VALIDATION_DOCUMENT_FRACTION, text, row.get("id")


def prepare_base(force=False):
    config.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    required = (config.TOKENIZER_PATH, config.TRAIN_TOKENS_PATH,
                config.VALIDATION_TOKENS_PATH, config.BASE_DOCUMENTS_PATH,
                config.DATA_MANIFEST_PATH)
    if all(path.exists() for path in required) and not force:
        manifest = read_manifest(config.DATA_MANIFEST_PATH)
        if manifest["config_fingerprint"] != config.data_fingerprint():
            raise RuntimeError("Base cache settings changed. Use prepare_data.py --force-base.")
        if tokenizer_hash() != manifest["fingerprint"]["tokenizer_sha256"]:
            raise RuntimeError("Base tokenizer does not match the cached tokens.")
        print("Using the local FineWeb-Edu token cache.")
        return manifest

    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    documents = _documents()
    spool = config.ARTIFACT_DIR / "tokenizer_seed.jsonl.tmp"
    temporary = [path.with_suffix(path.suffix + ".tmp") for path in required]
    tokenizer_tmp, train_tmp, val_tmp, docs_tmp, manifest_tmp = temporary
    try:
        train_docs = 0
        with spool.open("w", encoding="utf-8") as out:
            for is_val, text, doc_id in documents:
                out.write(json.dumps([is_val, text, doc_id], ensure_ascii=False) + "\n")
                train_docs += not is_val
                if train_docs >= config.TOKENIZER_TRAIN_DOCUMENTS:
                    break
        if train_docs < config.TOKENIZER_TRAIN_DOCUMENTS:
            raise RuntimeError("Not enough documents to train the tokenizer.")

        tokenizer = Tokenizer(models.BPE())
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=config.MODEL.vocab_size, min_frequency=2,
            special_tokens=list(config.SPECIAL_TOKENS),
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False,
        )

        def seed_texts():
            with spool.open(encoding="utf-8") as source:
                for line in source:
                    is_val, text, _ = json.loads(line)
                    if not is_val:
                        yield text[:config.TOKENIZER_DOCUMENT_CHARS]

        tokenizer.train_from_iterator(seed_texts(), trainer=trainer)
        if tokenizer.get_vocab_size() != config.MODEL.vocab_size:
            raise RuntimeError("Tokenizer vocabulary did not reach the configured size.")
        tokenizer.save(str(tokenizer_tmp))
        bos = tokenizer.token_to_id(config.BOS_TOKEN)
        eos = tokenizer.token_to_id(config.EOS_TOKEN)
        if bos is None or eos is None or config.MODEL.vocab_size > 32768:
            raise RuntimeError("Invalid tokenizer markers or int16 vocabulary size.")
        if sys.byteorder != "little" or array("h").itemsize != 2:
            raise RuntimeError("The token cache requires little-endian 16-bit integers.")

        def seed_documents():
            with spool.open(encoding="utf-8") as source:
                for line in source:
                    yield json.loads(line)

        counts = [0, 0]
        limits = [config.BASE_TRAIN_TOKENS, config.BASE_VALIDATION_TOKENS]
        stream = chain(seed_documents(), documents)
        next_report = 5_000_000
        with train_tmp.open("wb") as train, val_tmp.open("wb") as val, \
                docs_tmp.open("w", encoding="utf-8") as provenance:
            outputs = [train, val]
            while counts != limits:
                batch = list(islice(stream, 64))
                if not batch:
                    raise RuntimeError("FineWeb-Edu stream ended before the token budgets were filled.")
                encodings = tokenizer.encode_batch([row[1] for row in batch], add_special_tokens=False)
                for (is_val, _, doc_id), encoding in zip(batch, encodings):
                    index = int(is_val)
                    remaining = limits[index] - counts[index]
                    if remaining <= 0:
                        continue
                    ids = [bos, *encoding.ids, eos]
                    if len(ids) > remaining:
                        ids = ids[:remaining]
                        ids[-1] = eos
                    array("h", ids).tofile(outputs[index])
                    counts[index] += len(ids)
                    provenance.write(json.dumps([doc_id, "validation" if is_val else "train", len(ids)]) + "\n")
                if sum(counts) >= next_report:
                    print(f"FineWeb-Edu tokens | train {counts[0]:,} | validation {counts[1]:,}", flush=True)
                    next_report = (sum(counts) // 5_000_000 + 1) * 5_000_000

        digest = hashlib.sha256(tokenizer_tmp.read_bytes()).hexdigest()
        manifest = {
            "config_fingerprint": config.data_fingerprint(),
            "fingerprint": {**config.data_fingerprint(), "tokenizer_sha256": digest},
            "train_tokens": counts[0], "validation_tokens": counts[1],
            "storage_dtype": "int16", "source_ids": config.BASE_DOCUMENTS_PATH.name,
        }
        manifest_tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        for temp, path in zip(temporary, required):
            os.replace(temp, path)
        print(f"Saved {sum(counts):,} FineWeb-Edu tokens to disk.")
        return manifest
    finally:
        spool.unlink(missing_ok=True)
        for path in temporary:
            path.unlink(missing_ok=True)


def load_tokenized_data():
    if not config.DATA_MANIFEST_PATH.exists():
        raise FileNotFoundError("Run python prepare_data.py --base-only first.")
    manifest = read_manifest(config.DATA_MANIFEST_PATH)
    if manifest["config_fingerprint"] != config.data_fingerprint():
        raise RuntimeError("Base cache settings differ from config.py.")
    if tokenizer_hash() != manifest["fingerprint"]["tokenizer_sha256"]:
        raise RuntimeError("Tokenizer does not match the base cache.")

    def read(path, count):
        if not path.exists() or path.stat().st_size != count * 2:
            raise RuntimeError(f"Missing or incomplete token cache: {path}")
        return torch.from_file(str(path), shared=False, size=count, dtype=torch.int16)

    return (read(config.TRAIN_TOKENS_PATH, manifest["train_tokens"]),
            read(config.VALIDATION_TOKENS_PATH, manifest["validation_tokens"]), manifest)


def get_batch(data, batch_size, sequence_length, device, generator=None):
    if data.numel() <= sequence_length:
        raise ValueError("Token split is too short.")
    starts = torch.randint(0, data.numel() - sequence_length, (batch_size,), generator=generator)
    return batch_at(data, starts, sequence_length, device)


def batch_at(data, starts, sequence_length, device):
    offsets = torch.arange(sequence_length + 1)
    windows = data[starts[:, None] + offsets[None, :]]
    return (windows[:, :-1].to(device=device, dtype=torch.long),
            windows[:, 1:].to(device=device, dtype=torch.long))


def get_validation_example(data, tokenizer, prompt_tokens=48, target_tokens=48):
    size = prompt_tokens + target_tokens
    bos = tokenizer.token_to_id(config.BOS_TOKEN)
    eos = tokenizer.token_to_id(config.EOS_TOKEN)
    # Inspect a bounded prefix rather than materializing a mask of the entire cache.
    for start in range(min(data.numel() - size, 100_000)):
        if int(data[start]) != bos:
            continue
        ids = data[start + 1:start + 1 + size].tolist()
        if len(ids) == size and eos not in ids:
            prompt = tokenizer.decode(ids[:prompt_tokens], skip_special_tokens=True).strip()
            target = tokenizer.decode(ids[prompt_tokens:], skip_special_tokens=True).strip()
            if prompt and target:
                return prompt, target
    raise RuntimeError("Could not find a validation preview.")
