# MiniGPT architecture guide

MiniGPT is a dense, decoder-only Transformer sized for a roughly 110M
parameter budget. The model uses one shared next-token prediction path during
pretraining, supervised fine-tuning, and generation.

## End-to-end flow

```mermaid
flowchart LR
    A["FineWeb-Edu documents"] --> B["Byte-level BPE tokenizer"]
    B --> C["Packed token IDs<br/>BOS / EOS boundaries"]
    C --> D["Next-token pretraining<br/>train.py"]
    D --> E["Base checkpoint"]
    F["Nemotron Chat v3 conversations"] --> G["Role markers + masked labels"]
    B --> G
    E --> H["Supervised fine-tuning<br/>finetune.py"]
    G --> H
    H --> I["Instruction-tuned checkpoint"]
    J["Prompt / chat message"] --> K["Tokenize"]
    K --> L["23 decoder blocks<br/>with KV cache"]
    I --> L
    L --> M["Next-token sampling<br/>generate.py"]
    M --> N["Decoded text"]
```

## One decoder block

```mermaid
flowchart TD
    X["Hidden states x"] --> N1["RMSNorm"]
    N1 --> QKV["Project Q, K, V"]
    QKV --> R["Apply RoPE to Q and K"]
    R --> A["Causal scaled dot-product attention<br/>9 query heads : 3 KV heads"]
    A --> O["Output projection"]
    X --> ADD1["Residual add"]
    O --> ADD1
    ADD1 --> N2["RMSNorm"]
    N2 --> G["SwiGLU<br/>SiLU(gate) × up"]
    G --> DOWN["Down projection"]
    ADD1 --> ADD2["Residual add"]
    DOWN --> ADD2
    ADD2 --> Y["Output hidden states"]
```

Each diagram describes the actual implementation in `model.py`. The
architecture uses pre-normalization: each sublayer receives normalized
activations, and its output is added back to the residual stream.

## Configuration

| Setting | Value |
| --- | ---: |
| Vocabulary | 32,768 tokens |
| Context window | 512 tokens |
| Decoder blocks | 23 |
| Model width | 576 |
| Query heads | 9 |
| Key/value heads | 3 |
| Head dimension | 64 |
| SwiGLU hidden width | 1,792 |
| Positional encoding | RoPE, theta 10,000 |
| Normalization | Pre-norm RMSNorm, epsilon 1e-5 |
| Input/output embeddings | Tied |
| Linear biases | None |

Each block has two residual sublayers:

1. RMSNorm, grouped-query self-attention, output projection, residual add.
2. RMSNorm, SwiGLU feed-forward network, down projection, residual add.

RoPE is applied to query and key vectors. During packed base pretraining,
`<|bos|>` starts a new document, resets RoPE positions, and blocks attention
across document boundaries. Generation uses a KV cache with three stored
key/value heads per layer.

For code-level walkthroughs of tokenization, attention, the residual stream,
training objectives, optimizers, and inference, see [LEARN.md](LEARN.md).

## Parameter budget

The input embedding is also the output projection, so it is counted once.
RMSNorm contributes one learned scale per channel.

| Component | Calculation | Parameters |
| --- | --- | ---: |
| Tied token embedding | 32,768 × 576 | 18,874,368 |
| Attention projections per block | 2 × 576² + 2 × 576 × (3 × 64) | 884,736 |
| SwiGLU projections per block | 3 × 576 × 1,792 | 3,096,576 |
| Two RMSNorm scales per block | 2 × 576 | 1,152 |
| 23 decoder blocks | 23 × 3,982,464 | 91,596,672 |
| Final RMSNorm | 576 | 576 |
| **Total** |  | **110,471,616** |

`config.EXPECTED_PARAMETER_COUNT` is checked when training starts and is also
shown in the generation banner.

## Why this layout

The design keeps the parameter budget in the main decoder and uses a
deeper, narrower stack with grouped-query attention. RoPE, RMSNorm, SwiGLU,
pre-normalization, tied embeddings, and KV caching are established choices
for decoder language models. Query/key normalization, a learned per-head
attention gate, and the auxiliary multi-token prediction decoder are not part
of this model. They are not required by the standard next-token objective, and
the auxiliary decoder also added parameters that were inactive during ordinary
generation.

This is a compact Llama-style layout, not a claim of compatibility with Llama
weights or tooling. The implementation uses the project's own PyTorch module
names and checkpoint format.

## Checkpoints and training

Changing width, depth, head counts, and block contents changes every checkpoint
shape. A checkpoint made with the previous architecture cannot be loaded into
this one. Start a fresh base pretraining run, then run `finetune.py` to create
an instruction-tuned checkpoint. Tokenized data and tokenizer files are
independent of the model weights and can be reused when their data fingerprints
match the current configuration.

The base objective is standard next-token cross-entropy. Packed-document
boundaries are handled in both the attention mask and the positional IDs; the
EOS-to-next-document transition is ignored by the training loss. SFT continues
to mask system and user tokens while training on assistant turns.

## Research context

MobileLLM studies deep, narrow decoder models and embedding sharing at small
scales: [MobileLLM: Optimizing Sub-billion Parameter Language Models for
On-Device Use](https://arxiv.org/abs/2402.14905). This project borrows the
general direction, while retaining its own vocabulary, dimensions, and
training pipeline.
