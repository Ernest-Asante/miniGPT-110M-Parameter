# Learn MiniGPT: concepts, architecture, and code

This guide explains the ideas behind this repository and connects them to the
implementation. It assumes basic Python familiarity; calculus and linear
algebra are helpful, but the intuition comes first. The exact model settings
live in [config.py](config.py), the network in [model.py](model.py), and the
training and data pipelines in the files named below.

> **Scope:** MiniGPT is a small educational/research implementation, not a
> production assistant or a reproduction of any commercial model. A 110M
> parameter model trained on the bounded data described here has limited
> knowledge, instruction following, and reasoning ability.

## Learning path

1. [What is a language model?](#1-what-is-a-language-model)
2. [Transformer overview](#2-transformer-overview)
3. [Attention, step by step](#3-attention-step-by-step)
4. [Output scores and the learning objective](#4-output-scores-and-the-learning-objective)
5. [Data and reproducibility](#5-data-and-reproducibility)
6. [Configuration and training choices](#6-configuration-and-training-choices)
7. [KV cache: faster autoregressive generation](#7-kv-cache-faster-autoregressive-generation)
8. [Sampling and generation](#8-sampling-and-generation)
9. [Project map and hands-on path](#9-project-map-and-hands-on-path)
10. [Further reading](#10-further-reading)

## 1. What is a language model?

A language model estimates the next token given the tokens seen so far. For a
token sequence `t1, t2, ..., tn`, it learns conditional probabilities such as
`P(t(i+1) | t1...ti)`. It does not retrieve a hidden answer from a database:
generation repeatedly predicts a distribution, selects one token, then uses
that token as part of the next input.

Training adjusts numerical parameters so that the correct next token receives
a higher probability. These parameters are learned from examples; they are
not a list of explicit facts or hand-written rules. The model can produce a
plausible but incorrect continuation, so generated text should not be treated
as verified fact.

```mermaid
flowchart LR
    A["Prompt / context"] --> B["MiniGPT"]
    B --> C["Probability for each next token"]
    C --> D["Select one token"]
    D --> E["Append token to context"]
    E --> A
```

The loop is the key idea: MiniGPT predicts one token at a time, and each
selected token becomes part of the context for the next prediction.

### Tokens are not words

The tokenizer converts text into integer IDs. MiniGPT trains a byte-level
Byte-Pair Encoding (BPE) tokenizer with a vocabulary of 32,768 IDs, including
eight reserved markers. BPE begins with small byte-level pieces and repeatedly
merges frequent adjacent pieces. A common word may be one token, while an
unusual word may be several. Token IDs are indices, not values with a numeric
meaning.

The model first looks up each ID in a learned embedding table. Here the
embedding maps each token to a vector with 576 components. The same embedding
matrix is also used to score candidate output tokens (weight tying).

```mermaid
flowchart LR
    A["Text"] --> B["Byte-level BPE"]
    B --> C["Token IDs<br/>integers, not word meanings"]
    C --> D["Embedding lookup<br/>one 576-value vector per token"]
    D --> E["Transformer"]
    E --> F["Tied embedding matrix<br/>scores vocabulary tokens"]
```

## 2. Transformer overview

MiniGPT is a **decoder-only Transformer**: a stack of 23 blocks that can use
the current and earlier positions, but cannot use future tokens to predict
the next one. This left-to-right constraint is called causal attention.

At a high level:

```text
text -> token IDs -> token vectors
     -> [decoder block x 23]
     -> final normalization -> vocabulary scores -> next token
```

The network's hidden width is 576. Each decoder block has two sublayers:

1. **Self-attention** lets each token combine information from earlier tokens.
2. **SwiGLU feed-forward network** transforms each token's features.

Both use **pre-norm residual connections**. Before a sublayer, RMSNorm scales
the activations. The sublayer's result is added to its original input. The
residual stream gives information and gradients a direct path through many
layers, while pre-normalization helps stabilize deep stacks.

```mermaid
flowchart TD
    A["Token vectors"] --> B["Decoder block 1"]
    B --> C["Decoder block 2"]
    C --> D["..."]
    D --> E["Decoder block 23"]
    E --> F["Final RMSNorm"]
    F --> G["Vocabulary logits"]
    G --> H["Next-token distribution"]
    H --> I["Selected token joins context"]
```

Each of the 23 blocks has the same layout; the block's learned weights differ
by layer. The layer output is a new representation of every token, not a
separate predicted answer at every layer.

See [ARCHITECTURE.md](ARCHITECTURE.md) for Mermaid diagrams and the exact
parameter accounting.

## 3. Attention, step by step

Attention is a content-dependent way for a position to select and combine
information from other positions. In this implementation, a normalized hidden
vector at every position is projected into **queries (Q), keys (K), and values
(V)**:

1. Linear projections make Q, K, and V from the block input.
2. RoPE rotates Q and K to incorporate positions.
3. Each query is compared with keys using a dot product.
4. The causal mask rules out future positions (and, in packed pretraining,
   other documents).
5. Scaling and softmax turn the allowed scores into attention weights.
6. The weights combine values; an output projection returns the result to
   width 576.
7. The result is added to the block's residual input.

In compact mathematical form:

```text
Attention(Q, K, V) = softmax((Q K^T) / sqrt(head_dim) + mask) V
```

```mermaid
flowchart LR
    X["Normalized hidden states"] --> P["Linear projections"]
    P --> Q["Queries Q"]
    P --> K["Keys K"]
    P --> V["Values V"]
    Q --> QR["RoPE"]
    K --> KR["RoPE"]
    QR --> S["Scaled Q × Kᵀ scores"]
    KR --> S
    S --> M["Causal and optional document mask"]
    M --> SM["Softmax weights"]
    SM --> W["Weighted sum of V"]
    V --> W
    W --> O["Output projection"]
    O --> R["Residual add"]
```

The mask uses negative-infinity-like exclusions before softmax, giving
disallowed positions zero attention weight. PyTorch's
`scaled_dot_product_attention` performs the attention calculation.

For four positions in a single document, the causal mask has this shape.
`Allow` means the query may use that key; `Block` means a future token is
hidden from it:

| Query \ Key | t1 | t2 | t3 | t4 |
| --- | --- | --- | --- | --- |
| t1 | Allow | Block | Block | Block |
| t2 | Allow | Allow | Block | Block |
| t3 | Allow | Allow | Allow | Block |
| t4 | Allow | Allow | Allow | Allow |

### Heads and grouped-query attention (GQA)

The 576-wide representation is split across **9 query heads**, each of width
`576 / 9 = 64`. Multiple heads can learn different patterns of relationships.
Instead of having 9 independent key and value heads, MiniGPT has **3 KV
heads**. Each KV head is shared by three query heads (9:3 = 3).

This is grouped-query attention. Sharing K/V heads reduces the size of the
key/value projections and the inference cache. In this implementation,
`model.py` explicitly repeats each KV head three times before calling the
attention kernel. The compact, three-head version is what gets stored in the
KV cache; expansion is performed for the attention operation. The explicit
expansion also supports PyTorch/MPS combinations without native GQA kernels.

```mermaid
flowchart LR
    Q0["Query heads 0-2"] --> KV0["Shared KV head 0"]
    Q1["Query heads 3-5"] --> KV1["Shared KV head 1"]
    Q2["Query heads 6-8"] --> KV2["Shared KV head 2"]
    KV0 --> EXP["Expand each KV head 3 times for attention"]
    KV1 --> EXP
    KV2 --> EXP
    EXP --> ATT["9 query heads attend to 9 expanded KV heads"]
```

### Causal and document-boundary masks

During ordinary generation, causal attention means position `i` can use
positions `0...i`, never `i+1` or later. This prevents training from seeing
the answer it is supposed to predict.

Pretraining packs many independent documents into one long token cache.
`<|bos|>` marks a document start. When a training sequence contains an
interior `<|bos|>`, `model.py` builds a block-diagonal causal mask: tokens may
attend earlier tokens in the same document, but not tokens in a preceding
document. Position IDs for RoPE also restart at each such marker. The training
loop ignores the label after `<|eos|>` so the model is not trained to predict a
new document's start from the previous document's end.

These are separate safeguards: the attention mask prevents cross-document
context; the loss mask removes the cross-document next-token target.

```mermaid
flowchart LR
    subgraph D1["Document 1"]
        A["BOS pos 0"] --> B["token pos 1"]
        B --> C["EOS"]
    end
    subgraph D2["Document 2"]
        E["BOS pos 0"] --> F["token pos 1"]
        F --> G["EOS"]
    end
    C -. "no attention or next-token loss across boundary" .-> E
```

The dotted arrow shows physical adjacency in the packed token stream, not an
allowed attention edge. RoPE positions restart at each BOS, and the loss on
the EOS-to-next-document transition is ignored.

### Rotary positional embeddings (RoPE)

Attention by itself has no inherent notion of token order. RoPE injects
position into queries and keys by rotating pairs of their features by
position-dependent angles. Because the rotations affect the Q/K dot products,
attention can make use of relative-position information.

MiniGPT uses `rope_theta = 10,000` and a head dimension of 64. The cosine and
sine tables are created up to the configured context length. Position resets
at packed document boundaries, as described above. RoPE is not an embedding
table added to every hidden state; it rotates Q and K inside attention.

```mermaid
flowchart LR
    Q["Query feature pairs"] --> RQ["Rotate by position-dependent angles"]
    K["Key feature pairs"] --> RK["Rotate by position-dependent angles"]
    RQ --> DOT["Q-K dot products reflect content and relative position"]
    RK --> DOT
    TH["rope_theta = 10,000"] --> RQ
    TH --> RK
```

### RMSNorm and residual paths

RMSNorm normalizes a vector by its root-mean-square magnitude and multiplies
by a learned scale. Each attention and feed-forward sublayer has its own
RMSNorm, and there is a final RMSNorm before vocabulary scoring. The epsilon
`1e-5` protects the calculation from division by zero. RMSNorm does not
subtract the mean, unlike LayerNorm.

After each attention or feed-forward operation, MiniGPT adds that operation's
output to its input. At initialization, attention-output and feed-forward
down-projection weights are scaled by `1 / sqrt(2 * layers)`; this is
`1 / sqrt(46)` for 23 layers. This is an initialization choice, not a runtime
multiplier applied to every residual addition.

```mermaid
flowchart LR
    X["Input x"] --> N["RMSNorm"]
    N --> AT["Attention sublayer"]
    X --> A["Add"]
    AT --> A
    A --> XP["Updated x"]
    XP --> N2["RMSNorm"]
    N2 --> FF["Feed-forward sublayer"]
    XP --> A2["Add"]
    FF --> A2
    A2 --> Y["Block output"]
```

### SwiGLU feed-forward network

Attention mixes information **between sequence positions**. The feed-forward
network works independently at each position to transform its features. The
SwiGLU used here has two input projections and one output projection:

```text
SwiGLU(x) = down( SiLU(gate(x)) * up(x) )
```

`SiLU` is a smooth activation; element-wise multiplication gates the `up`
features. The intermediate size is 1,792, then `down` projects back to width
576. All three linear layers are bias-free.

```mermaid
flowchart LR
    X["Input features"] --> G["gate projection"]
    X --> U["up projection"]
    G --> SI["SiLU"]
    SI --> MUL["Element-wise multiply"]
    U --> MUL
    MUL --> DOWN["down projection"]
    DOWN --> Y["Output features"]
```

### The complete block

In simplified pseudocode:

```text
x = x + attention(RMSNorm(x))
x = x + SwiGLU(RMSNorm(x))
```

The real implementation also handles RoPE, causal/document masks, optional
cached K/V tensors, and the attention/output shape transformations. The same
block structure repeats 23 times.

The simplified code is a residual-flow view: both branches start from the
latest hidden state, and each branch adds its transformed result back to that
state.

```mermaid
flowchart TD
    X["x: hidden states"] --> N1["RMSNorm"]
    N1 --> ATT["Causal GQA + RoPE"]
    ATT --> O["Attention output projection"]
    X --> ADD1["Residual add"]
    O --> ADD1
    ADD1 --> N2["RMSNorm"]
    N2 --> FF["SwiGLU: gate, up, SiLU, multiply, down"]
    FF --> ADD2["Residual add"]
    ADD1 --> ADD2
    ADD2 --> Y["Block output"]
```

## 4. Output scores and the learning objective

After the final RMSNorm, a linear projection produces one score (logit) for
each of the 32,768 vocabulary tokens. The projection uses the same weights as
the input token embedding, so there is no separate output matrix. Softmax
converts logits to a probability distribution when sampling or interpreting
predictions.

Pretraining uses **next-token cross-entropy**: compare the predicted
distribution at each position with the actual next token, and minimize the
negative log-probability assigned to that target. The input and target streams
are shifted by one token. A lower loss means better average prediction on that
evaluation sample; it does not by itself prove useful behavior or factuality.

```mermaid
flowchart LR
    A["Input tokens x"] --> M["MiniGPT"]
    M --> L["Logits at each position"]
    L --> P["Softmax probabilities"]
    B["Next-token targets y<br/>shifted by one position"] --> CE["Cross-entropy"]
    P --> CE
    CE --> LOSS["Average training loss"]
    LOSS --> GRAD["Backpropagate gradients"]
    GRAD --> UPDATE["Optimizer updates parameters"]
```

### Base pretraining

`train.py` trains the randomly initialized model on next-token prediction over
the FineWeb-Edu token stream. This stage teaches broad continuation patterns;
it does not by itself give the model the conversational behavior of an
assistant.

```mermaid
flowchart LR
    D["FineWeb-Edu text"] --> TOK["Tokenizer"]
    TOK --> X["Input token windows"]
    TOK --> Y["Next-token targets"]
    X --> LM["Next-token loss"]
    Y --> LM
    LM --> UP["Update all model weights"]
```

### Supervised fine-tuning (SFT)

`finetune.py` starts with the best base checkpoint and continues training on
conversation examples. The input includes system, user, and assistant turns,
but the loss labels for system and user tokens are `-100` (ignored by
PyTorch's cross-entropy). Labels include all assistant turns, including the
assistant-end marker. Thus those messages provide context while the model is
trained to produce assistant turns.

The conversation markers are special tokens rather than ordinary text:

```text
<|system_start|>...<|system_end|>
<|user_start|>...<|user_end|>
<|assistant_start|>...<|assistant_end|>
```

If an SFT conversation has no system turn, preparation prepends the
`CHAT_SYSTEM_PROMPT` in `config.py`. Examples longer than the 513-token
input/target sequence limit are skipped. This is supervised imitation of
reference answers, not reinforcement learning and not a guarantee of
correctness.

```mermaid
flowchart LR
    C["Conversation"] --> S["System and user tokens<br/>labels = -100"]
    C --> A["Assistant tokens<br/>labels = target token IDs"]
    S --> CTX["Full conversation is model context"]
    A --> CTX
    CTX --> LOSS["Cross-entropy trains assistant turns"]
    BASE["Best base checkpoint"] --> FT["SFT updates"]
    LOSS --> FT
```

## 5. Data and reproducibility

The pinned dataset identifiers, revisions, limits, and cache paths are defined
in [config.py](config.py). Revisions pin the source snapshot used by the
preparation scripts; a pin helps reproducibility but does not replace checking
the dataset's current terms.

| Purpose | Dataset and source URL | Preparation in this project |
| --- | --- | --- |
| Base pretraining | [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), subset `sample/10BT` | Up to 5 billion tokens total, with 4.99B train and 10M validation tokens |
| Instruction tuning | [Nemotron-SFT-Instruction-Following-Chat-v3](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Instruction-Following-Chat-v3) | Bounded source sample, up to 30,000 train and 1,500 validation conversations |

`data.py` uses local parquet files if present, otherwise streams the pinned
FineWeb-Edu revision. It trims documents to 100,000 characters, deduplicates
by a BLAKE2b digest, assigns documents to train or validation, and places
document markers around tokenized text. The tokenizer is trained on the first
10,000 training documents (up to 16,000 characters each). Token IDs are stored
as little-endian `int16` files, with manifests that fingerprint the source
settings and tokenizer.

`sft_data.py` reads the pinned chat data file, filters malformed, duplicate,
or oversized conversations, then encodes examples with the base tokenizer.
The first 1,500 examples that fit are reserved for validation, followed by up
to 30,000 training examples. The processed data and manifest files live under
`artifacts/`.

The dataset providers control the source content and its license. Check the
linked dataset cards and terms before training, publishing, or redistributing
derived datasets or model weights. The `.gitignore` excludes generated data,
checkpoints, and `.venv`; do not commit those large artifacts by default.

```mermaid
flowchart TD
    FW["Pinned FineWeb-Edu revision"] --> PREP["data.py"]
    PREP --> TOK["Train byte-level BPE on 10,000 training docs"]
    TOK --> CACHE["Encode bounded train / validation token caches"]
    CHAT["Pinned Nemotron Chat v3 file"] --> SFT["sft_data.py"]
    TOK --> SFT
    SFT --> CHATCACHE["Filter, encode, and split chat examples"]
    CACHE --> TRAIN["train.py"]
    CHATCACHE --> FT["finetune.py"]
    TRAIN --> BASE["Base checkpoint"]
    BASE --> FT
```

## 6. Configuration and training choices

The canonical values are in `config.py`; they are not inferred from a hosted
model. The checkpoint stores its model configuration and data fingerprint,
and training/inference code checks those values to avoid silently loading
incompatible weights.

### Model settings

| Setting | Value | Why it matters |
| --- | ---: | --- |
| Vocabulary | 32,768 | Number of token IDs the model can represent |
| Context length | 512 | Maximum tokens processed at once; longer prompts are truncated for generation |
| Layers | 23 | Sequential transformations of the residual stream |
| Width | 576 | Number of features per token between layers |
| Query / KV heads | 9 / 3 | Multi-head attention with three query heads sharing each KV head |
| Head dimension | 64 | Width of each attention head (`576 / 9`) |
| SwiGLU hidden width | 1,792 | Intermediate feed-forward feature count |
| RoPE theta | 10,000 | Sets the RoPE frequency scale |
| RMSNorm epsilon | `1e-5` | Numerical stabilizer |
| Trainable parameters | 110,471,616 | Checked against `EXPECTED_PARAMETER_COUNT` |

The input embedding is tied to the output scoring matrix; linear layers have
no bias. The architecture guide shows how these choices yield the parameter
count. Changing structural settings changes checkpoint tensor shapes and
requires compatible weights (normally a fresh pretraining run).

```mermaid
flowchart LR
    CFG["config.py<br/>dimensions + seed + dataset pins"] --> INIT["Model and data preparation"]
    CFG --> SCHED["Training schedules"]
    INIT --> CKPT["Checkpoint stores model config + data fingerprint"]
    CKPT --> CHECK["Load-time compatibility checks"]
```

### Base training schedule

`train.py` uses a total train-token budget of 4.99B, sampled in 512-token
blocks. The micro-batch is 2 and gradient accumulation is 16, giving
`2 * 16 * 512 = 16,384` tokens per full optimizer update. Gradient
accumulation computes several smaller forward/backward passes before one
optimizer update; it does not make the model's context longer.

The learning rate warms up linearly for 2% of updates, stays at its peak for
most of training, then decays with a cosine tail over 15% to 10% of the peak.
This is a Warmup-Stable-Decay (WSD) schedule. Peak learning rate is `6e-4`,
and gradients are clipped to norm 1.0 to limit unusually large updates.

By default, 2D hidden-layer weights use PyTorch Muon (momentum 0.95,
`match_rms_adamw` adjustment, weight decay 0.1); the token embedding and
one-dimensional normalization scales use AdamW with zero weight decay. Use
`--optimizer adamw` as an alternative, with weight decay on 2D hidden weights
and no decay on embeddings/norms. Muon requires PyTorch 2.9 or newer.

```mermaid
flowchart LR
    W["2% linear warmup"] --> S["83% stable peak learning rate"]
    S --> D["15% cosine decay to 0.1 × peak"]
    P["2D hidden weights"] --> MUON["Muon by default"]
    E["Embedding + RMSNorm scales"] --> ADAM["AdamW, zero weight decay"]
```

### SFT schedule

SFT uses 2 epochs over 30,000 examples, micro-batch 1, and accumulation 8.
AdamW is the default (Muon can be selected); peak learning rate is `3e-5`,
with weight decay `0.01` for 2D hidden weights and zero for embeddings and
normalization scales. Its WSD schedule uses 5% warmup and a cosine tail over
20% to 20% of the peak learning rate. Gradients are clipped to 1.0.

These are project configuration choices, not universal optimal values. The
smallest reliable way to tune them is to change one variable at a time,
record the configuration and seed, and compare held-out loss plus qualitative
samples.

```mermaid
flowchart LR
    W["5% linear warmup"] --> S["75% stable learning rate"]
    S --> D["20% cosine decay to 0.2 × peak"]
    B["Micro-batch 1"] --> ACC["Accumulate gradients across 8 examples"]
    ACC --> UP["One optimizer update"]
    D --> UP
```

### Precision and hardware

The scripts support CPU, Apple MPS, and CUDA, with automatic device selection.
Automatic precision tries BF16 autocast on supported accelerator hardware and
falls back when that probe is not supported. FP16 CUDA uses gradient scaling;
CPU defaults to FP32. MPS means PyTorch operations run through Apple's Metal
backend, not the Neural Engine. Available memory and speed depend on the
hardware and installed PyTorch build.

As of December 2026, this project's current training run is still in progress
on an Apple M1 MacBook with 16 GB of unified memory. Its estimated completion
is February 2027 because of the hardware limits; the date is approximate and
can shift with throughput or interruptions. The SFT stage is run separately
after base pretraining.

## 7. KV cache: faster autoregressive generation

For a prompt of `n` tokens, a naive generator could re-run the entire
`n+1`-token prefix for every next token. At each layer, attention would
recompute keys and values for all prior positions.

The **key/value cache** stores those prior K and V tensors for every decoder
layer. On the next generation step, the model computes Q/K/V only for the new
token, appends its K/V to the cache, and attends to the cached keys and values.
This avoids repeatedly recomputing the prefix's projections. It does not
remove attention over the prior context, and it consumes memory proportional
to layers, cached positions, KV heads, and head dimension.

Here, the cache stores 3 KV heads per layer, each with head dimension 64. The
stored tensors are concatenated along the sequence dimension. When the 512
token context limit is reached, `generate.py` rebuilds the cache from the
latest 512 tokens; it does not implement a continuously shifting cache.
Interactive chat currently starts a fresh prompt for each question rather
than retaining conversation history across turns.

```mermaid
sequenceDiagram
    participant P as Prompt tokens
    participant M as MiniGPT layers
    participant C as Per-layer KV cache
    participant G as Generator
    P->>M: Run prompt once
    M->>C: Store K and V for prompt positions
    M->>G: Return next-token logits
    G->>M: Send selected new token
    M->>C: Append only new token K and V
    M->>G: Attend to cached K/V and return next logits
    Note over P,C: At 512 cached tokens, rebuild cache from latest 512 tokens
```

## 8. Sampling and generation

At each step, the model returns vocabulary logits. `generate.py` selects a
token according to:

- **Temperature 0:** greedy selection of the highest-scoring token.
- **Temperature above 0:** divide logits by the temperature, then sample from
  the resulting softmax probabilities. Lower temperatures concentrate the
  distribution; higher temperatures flatten it.
- **Top-k:** optionally keep only the `k` highest-scoring logits before
  sampling. The CLI default is 40.
- **Stop tokens:** generation ends at `<|eos|>`; chat also stops at the
  assistant-end marker.

The prompt is encoded, prefixed with `<|bos|>`, and truncated to the context
window if needed. A text continuation prompt is not automatically wrapped in
chat role markers. `--chat` uses the project's system and user markers, but
each question starts fresh. These details matter when comparing outputs.

```mermaid
flowchart TD
    A["Prompt"] --> B["Tokenize + prepend BOS"]
    B --> C["Run prompt and build KV cache"]
    C --> D["Get next-token logits"]
    D --> E["Temperature + optional top-k sampling"]
    E --> F{"Stop token?"}
    F -- "Yes" --> I["Decode generated tokens"]
    F -- "No" --> G["Append selected token"]
    G --> H{"At token limit?"}
    H -- "Yes" --> I
    H -- "No" --> J["Update KV cache with new token"]
    J --> D
```

## 9. Project map and hands-on path

| File | Role |
| --- | --- |
| `config.py` | Model dimensions, dataset revisions, token limits, paths, and schedule settings |
| `model.py` | Embeddings, RoPE, GQA, masks, decoder blocks, output logits, and cache |
| `data.py` | FineWeb-Edu streaming, tokenizer training, token caches, and batches |
| `sft_data.py` | Chat filtering, conversation encoding, and assistant-only SFT labels |
| `prepare_data.py` | Data preparation entry point; does not start training |
| `train.py` | Base next-token pretraining |
| `finetune.py` | Supervised fine-tuning from the base checkpoint |
| `generate.py` | Model loading, sampling, cache-based generation, and chat loop |

Suggested exploration:

1. Read `ModelConfig` in `config.py`, then trace a batch through
   `MiniGPT.forward` in `model.py`.
2. Follow `CausalAttention.forward`: identify the projection shapes, RoPE,
   cache concatenation, GQA expansion, attention call, and output projection.
3. Follow `DecoderBlock.forward` to see where normalization and residual adds
   occur.
4. Compare the `labels` made by `encode_conversation` in `sft_data.py` with
   the one-token shift in `finetune.py`.
5. Trace `generate` in `generate.py`: compare the initial full-prompt pass
   with one-token cached passes.
6. Change an experiment only after recording the original configuration;
   incompatible architecture changes require matching checkpoints.

```mermaid
flowchart LR
    CFG["config.py"] --> DATA["data.py / sft_data.py"]
    DATA --> PREP["prepare_data.py"]
    PREP --> BASE["train.py"]
    BASE --> CKPT["best_model.pt"]
    CKPT --> FT["finetune.py"]
    PREP --> FT
    FT --> SFT["best_sft_model.pt"]
    SFT --> GEN["generate.py"]
    BASE --> GEN
```

## 10. Further reading

- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
  — the original Transformer paper.
- Su et al., [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)
  — rotary position embeddings.
- Ainslie et al., [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245)
  — grouped-query attention.
- Shazeer, [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)
  — gated feed-forward variants, including SwiGLU.
- Zhang and Sennrich, [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467)
  — RMSNorm.
- [FineWeb-Edu dataset card](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)
  and [Nemotron Chat v3 dataset card](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Instruction-Following-Chat-v3)
  — source data, descriptions, and terms.
