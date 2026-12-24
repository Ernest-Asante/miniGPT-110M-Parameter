# MiniGPT

A small, from-scratch language model project with separate base-pretraining
and instruction-tuning stages. Its dense decoder has 110,471,616 trainable
parameters. It is an experiment, not a ChatGPT-equivalent model; math and
reasoning will remain limited.

## Documentation

- [LEARN.md](LEARN.md) is a guided introduction to language models, Transformers,
  this model's attention and feed-forward layers, training data, configuration,
  and generation-time KV caching.
- [ARCHITECTURE.md](ARCHITECTURE.md) contains the model diagram and parameter
  breakdown.

The `.gitignore` excludes `.venv/`, the generated `artifacts/` directory, and
dataset-shard, token-cache, and checkpoint files. These local files are not
included in a fresh clone or ordinary Git push. Prepare the data locally
before training; cache preparation can use substantial disk space and network
data, while a completed local cache is reused on later runs. Do not force-add
datasets, caches, or checkpoints to GitHub. Ignore rules do not untrack files
that were already committed, so check the Git status before pushing.

## Training status

As of December 2026, the current training run is still in progress on an Apple
M1 MacBook with 16 GB of unified memory. Because of the hardware limitations,
the estimated completion is February 2027. This is an estimate and may change
with training speed or interruptions. Base pretraining is followed by the
separate supervised fine-tuning stage described below.

## Model

- **110,471,616 trainable parameters** (`EXPECTED_PARAMETER_COUNT` in `config.py`), all used by the same decoder during pretraining, SFT, and inference
- 32,768-token byte-level BPE vocabulary with 8 reserved special tokens (`<|bos|>`, `<|eos|>`, and start/end markers for `system`, `user`, and `assistant`)
- 23 pre-norm decoder blocks, width 576, grouped-query attention (9 query heads, 3 KV heads, head dim 64), and 1,792-wide SwiGLU feed-forward layers
- 512-token context window, RoPE (`rope_theta = 10,000.0`), and learnable `nn.RMSNorm` (`norm_eps = 1e-5`)
- **Document-boundary attention masking and RoPE position reset** at `<|bos|>` boundaries during packed pretraining (plus loss masking on `<|eos|>` → next-document transitions)
- No linear biases, tied input/output embeddings, and residual projection scaling (`1 / sqrt(2 * layers)`)
- Causal PyTorch scaled dot-product attention (with explicit KV expansion for MPS compatibility) and KV-cache support used in `generate.py`

| Component | Parameters | Notes |
| :--- | ---: | :--- |
| Token embedding (tied output) | `18,874,368` | `32,768 × 576` |
| 23 decoder blocks | `91,596,672` | `3,982,464` per block |
| Final `RMSNorm` | `576` | `width = 576` |
| **Total** | **`110,471,616`** | Full model; no auxiliary parameters |

The design uses a deeper, narrower Llama-style decoder with grouped-query
attention, RoPE, RMSNorm, SwiGLU, and tied embeddings. Per-head attention gates,
Q/K normalization, and the auxiliary MTP block were removed so the parameter
budget is spent on the shared next-token predictor. See [ARCHITECTURE.md](ARCHITECTURE.md)
for the model diagram and parameter breakdown, and [LEARN.md](LEARN.md) for a
layer-by-layer explanation. This architecture change requires a fresh base
pretraining run; checkpoints from the previous layout do not load.

## Base-pretraining data

The base model uses
[`HuggingFaceFW/fineweb-edu`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)
(subset `sample/10BT`, pinned revision
`87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`).

`data.py` reads local parquet files under
`artifacts/fineweb_edu_sample_10BT/sample/10BT/` when present (falling back to
streaming from the pinned Hugging Face revision), truncates documents to
`MAX_DOCUMENT_CHARS = 100,000`, deduplicates them by BLAKE2b hash, and writes
local little-endian `int16` token caches under `artifacts/`:

- **4,990,000,000** training tokens (`artifacts/base_train.i16`)
- **10,000,000** held-out validation tokens (`artifacts/base_validation.i16`)
- **5,000,000,000** total tokens (~10.0 GB on disk)
- Tokenizer trained on `10,000` training documents (first `16,000` characters each), saved to `artifacts/tokenizer.json`
- Provenance and cache fingerprint saved to `artifacts/base_documents.jsonl` and `artifacts/base_manifest.json`

Once preparation finishes, base training reads local token files and needs no
network access.

## Instruction-tuning data

Base pretraining alone does not teach the model to answer in an assistant style.
`sft_data.py` downloads a bounded sample from
[`nvidia/Nemotron-SFT-Instruction-Following-Chat-v3`](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Instruction-Following-Chat-v3)
(`data/instruction_following.jsonl`, pinned revision
`e75cb65e447778d136d0a64ecc08f33b200e5b4c`) into
`artifacts/chat_v3_source.jsonl` (up to `40,000` deduplicated usable
conversations with total character length `<= 1,900`).

It then encodes conversations that fit within `context_length + 1` (`513`)
tokens, prepending `CHAT_SYSTEM_PROMPT` when a conversation does not start with
a `system` message, and saves:

- **30,000** train examples (`artifacts/sft_train.jsonl`)
- **1,500** validation examples (`artifacts/sft_validation.jsonl`)
- Manifest and fingerprint (`artifacts/sft_manifest.json`, including `skipped_too_long`)

The SFT loss is applied to **all assistant turns**; system and user turns remain
context (masked with `-100`).

## Prepare and train

Python 3.10 or newer is recommended (`torch.optim.Muon` requires PyTorch >= 2.9;
otherwise pass `--optimizer adamw`). On Apple Silicon, use a native macOS
terminal with a PyTorch installation that can access MPS.

From the cloned repository directory:

    python3 -m venv .venv
    source .venv/bin/activate

    # Install dependencies.
    python -m pip install -r requirements.txt

    # Download and prepare base and SFT data caches (never starts training).
    python prepare_data.py

    # Base pretraining: auto prefers MPS, bf16 autocast where supported, and Muon+AdamW.
    python train.py --device mps

    # Run after base pretraining; starts from artifacts/best_model.pt.
    python finetune.py --device mps

    # Chat with the instruction-tuned checkpoint (KV-cached; each question starts fresh).
    python generate.py --sft --chat --device mps

If you only want to pretrain the base model, use
`python prepare_data.py --base-only` to skip downloading and preparing the
instruction-tuning data. The default `python prepare_data.py` prepares both
datasets; it reuses valid local caches. Hugging Face authentication is only
needed if the dataset source requires it; log in with `hf auth login` when
prompted.

`prepare_data.py` accepts `--base-only`, `--chat-only`, `--sft-only`,
`--force-base`, `--force-chat`, and `--force-sft`. Both `train.py` and
`finetune.py` accept `--device {auto,mps,cpu,cuda}`,
`--precision {auto,bf16,fp16,fp32}`, `--optimizer {muon,adamw}`, and `--resume`.

Resume an interrupted stage with:

    python train.py --device mps --resume
    python finetune.py --device mps --resume

### Schedules

- **Base pretraining (`train.py`):** 4,990,000,000 training tokens (`9,746,093`
  non-overlapping 512-token blocks), `304,566` optimizer updates
  (`MICRO_BATCH_SIZE = 2`, `GRAD_ACCUMULATION_STEPS = 16`, `16,384`
  tokens/update), **Muon** (`adjust_lr_fn = "match_rms_adamw"`, momentum `0.95`,
  weight decay `0.1`) for 2D hidden weights + **AdamW** (`betas = (0.9, 0.95)`,
  weight decay `0.0`) for embeddings and `RMSNorm` scales, **WSD** schedule
  (peak LR `6e-4`, `2%` warmup, `83%` stable, `15%` cosine decay to `0.1x`),
  and grad clip `1.0`. Training and validation losses print together every `50`
  updates (`EVAL_BATCHES = 32`) with a held-out continuation preview whose
  prompt rotates every `500` updates.
- **Supervised fine-tuning (`finetune.py`):** `2` epochs (`3,750`
  updates/epoch, `7,500` total updates), `SFT_MICRO_BATCH_SIZE = 1`,
  `SFT_GRAD_ACCUMULATION_STEPS = 8`, weight-decay-grouped **AdamW**
  (`betas = (0.9, 0.95)`, peak LR `3e-5`, weight decay `0.01` on 2D hidden
  weights and `0.0` on embeddings/norms, grad clip `1.0`), **WSD** schedule
  (`5%` warmup, `20%` cosine decay to `0.2x`). Logs every `100` updates;
  validates every `100` updates and at each epoch end (`SFT_EVAL_EXAMPLES = 32`)
  with a deterministic preview (`max_new_tokens = 32`).

`--device mps` requires the MPS backend to be visible to the Python process.
PyTorch's MPS backend runs operations on Apple's Metal GPU; it does not use the
Neural Engine. Use `--device cuda` for CUDA GPUs, or `--device cpu --optimizer adamw`
for CPU execution (Muon's Newton–Schulz iterations are much slower on CPU FP32).

## Optional later stages

- **Context extension + annealing:** Before SFT, run a short WSD decay phase at
  `context_length = 1024–2048` (raising `rope_theta`) on curated high-quality
  data so longer reasoning examples are not dropped by the `513`-token SFT cap.
- **On-policy distillation / GRPO:** At ~100M scale, distilling from a stronger
  teacher before light GRPO on verifiable tasks is generally more effective than
  RL from scratch. Keep the validation split held out for evaluation.
- **Research ablations:** Candidate next experiments include Engram-style hashed
  $N$-gram conditional memory in early layers and Block AttnRes across depth.

## Project files

- `config.py` — model hyperparameters, dataset pins, paths, and both training schedules
- `model.py` — 110M decoder-only Transformer with GQA, RoPE, document-boundary masking, RMSNorm, SwiGLU, tied embeddings, and KV cache
- `data.py` — local/streaming FineWeb-Edu loading, BPE tokenizer training, `int16` token cache, and batching
- `sft_data.py` — bounded Nemotron Chat v3 download and all-assistant-turn SFT encoding
- `prepare_data.py` — downloads and prepares local data caches without starting training
- `train.py` — base-model pretraining with Muon+AdamW, WSD schedule, autocast, and document-aware attention
- `finetune.py` — supervised instruction tuning starting from `artifacts/best_model.pt`
- `generate.py` — KV-cached base continuation and single-turn-per-prompt chat
- `ARCHITECTURE.md` — model diagrams, configuration summary, and parameter accounting
- `LEARN.md` — educational guide to the concepts and implementation choices

The datasets are pinned to specific revisions for repeatability. Review the
linked dataset cards and terms before training or redistributing data,
checkpoints, or generated outputs. This repository does not include prepared
data or trained model weights.
