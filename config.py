"""Configuration for the new, randomly initialized MiniGPT run."""

from dataclasses import asdict, dataclass
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARTIFACT_DIR = ROOT / "artifacts"


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 32_768
    context_length: int = 512
    width: int = 576
    layers: int = 23
    heads: int = 9
    kv_heads: int = 3
    mlp_hidden: int = 1_792
    rope_theta: float = 10_000.0
    norm_eps: float = 1e-5


MODEL = ModelConfig()
EXPECTED_PARAMETER_COUNT = 110_471_616
SEED = 1337

BASE_DATASET = "HuggingFaceFW/fineweb-edu"
BASE_REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
BASE_SUBSET = "sample/10BT"
BASE_TOTAL_TOKENS = 5_000_000_000
BASE_VALIDATION_TOKENS = 10_000_000
BASE_TRAIN_TOKENS = BASE_TOTAL_TOKENS - BASE_VALIDATION_TOKENS
TOKENIZER_TRAIN_DOCUMENTS = 10_000
TOKENIZER_DOCUMENT_CHARS = 16_000
MAX_DOCUMENT_CHARS = 100_000
VALIDATION_DOCUMENT_FRACTION = BASE_VALIDATION_TOKENS / BASE_TOTAL_TOKENS

CHAT_DATASET = "nvidia/Nemotron-SFT-Instruction-Following-Chat-v3"
CHAT_REVISION = "e75cb65e447778d136d0a64ecc08f33b200e5b4c"
CHAT_FILE = "data/instruction_following.jsonl"
CHAT_STREAM_OFFSET = 0
CHAT_SOURCE_EXAMPLES = 40_000
CHAT_TRAIN_EXAMPLES = 30_000
CHAT_VALIDATION_EXAMPLES = 1_500
CHAT_MAX_CHARS = 1_900

BASE_LOCAL_DIR = ARTIFACT_DIR / "fineweb_edu_sample_10BT"
TOKENIZER_PATH = ARTIFACT_DIR / "tokenizer.json"
TRAIN_TOKENS_PATH = ARTIFACT_DIR / "base_train.i16"
VALIDATION_TOKENS_PATH = ARTIFACT_DIR / "base_validation.i16"
BASE_DOCUMENTS_PATH = ARTIFACT_DIR / "base_documents.jsonl"
DATA_MANIFEST_PATH = ARTIFACT_DIR / "base_manifest.json"
CHAT_SOURCE_PATH = ARTIFACT_DIR / "chat_v3_source.jsonl"
CHAT_SOURCE_MANIFEST_PATH = ARTIFACT_DIR / "chat_v3_source_manifest.json"
SFT_TRAIN_PATH = ARTIFACT_DIR / "sft_train.jsonl"
SFT_VALIDATION_PATH = ARTIFACT_DIR / "sft_validation.jsonl"
SFT_MANIFEST_PATH = ARTIFACT_DIR / "sft_manifest.json"
CHECKPOINT_PATH = ARTIFACT_DIR / "checkpoint.pt"
BEST_MODEL_PATH = ARTIFACT_DIR / "best_model.pt"
SFT_CHECKPOINT_PATH = ARTIFACT_DIR / "sft_checkpoint.pt"
BEST_SFT_MODEL_PATH = ARTIFACT_DIR / "best_sft_model.pt"

# Special tokens are reserved in the tokenizer in this exact order.
SPECIAL_TOKENS = (
    "<|bos|>", "<|eos|>", "<|system_start|>", "<|system_end|>",
    "<|user_start|>", "<|user_end|>", "<|assistant_start|>", "<|assistant_end|>",
)
BOS_TOKEN, EOS_TOKEN = SPECIAL_TOKENS[:2]
ROLE_TOKENS = {
    "system": SPECIAL_TOKENS[2:4],
    "user": SPECIAL_TOKENS[4:6],
    "assistant": SPECIAL_TOKENS[6:8],
}
CHAT_SYSTEM_PROMPT = (
    "You are a concise, helpful assistant. For arithmetic, show a short calculation "
    "and state the final answer. If you are unsure, say so."
)

MICRO_BATCH_SIZE = 2
GRAD_ACCUMULATION_STEPS = 16
EFFECTIVE_BATCH_TOKENS = MICRO_BATCH_SIZE * GRAD_ACCUMULATION_STEPS * MODEL.context_length
TRAIN_BLOCKS = (BASE_TRAIN_TOKENS - 1) // MODEL.context_length
MAX_STEPS = math.ceil(TRAIN_BLOCKS / (MICRO_BATCH_SIZE * GRAD_ACCUMULATION_STEPS))
LEARNING_RATE = 6e-4
WEIGHT_DECAY = 0.1
GRADIENT_CLIP = 1.0
WARMUP_FRACTION = 0.02
DECAY_FRACTION = 0.15
MIN_LR_RATIO = 0.1
EVAL_INTERVAL = 50
EVAL_BATCHES = 32

SFT_EPOCHS = 2
SFT_MICRO_BATCH_SIZE = 1
SFT_GRAD_ACCUMULATION_STEPS = 8
SFT_LEARNING_RATE = 3e-5
SFT_WEIGHT_DECAY = 0.01
SFT_WARMUP_FRACTION = 0.05
SFT_DECAY_FRACTION = 0.2
SFT_MIN_LR_RATIO = 0.2
SFT_LOG_INTERVAL = 100
SFT_EVAL_INTERVAL = 100
SFT_EVAL_EXAMPLES = 32
SFT_PREVIEW_MAX_NEW_TOKENS = 32


def model_config_dict() -> dict:
    return asdict(MODEL)


def data_fingerprint() -> dict:
    return {
        "dataset": BASE_DATASET, "revision": BASE_REVISION, "subset": BASE_SUBSET,
        "total_tokens": BASE_TOTAL_TOKENS, "validation_tokens": BASE_VALIDATION_TOKENS,
        "vocab_size": MODEL.vocab_size, "tokenizer_documents": TOKENIZER_TRAIN_DOCUMENTS,
        "max_document_chars": MAX_DOCUMENT_CHARS, "seed": SEED,
    }


def sft_data_fingerprint() -> dict:
    return {
        "dataset": CHAT_DATASET, "revision": CHAT_REVISION, "file": CHAT_FILE,
        "source_examples": CHAT_SOURCE_EXAMPLES, "train_examples": CHAT_TRAIN_EXAMPLES,
        "validation_examples": CHAT_VALIDATION_EXAMPLES, "max_chars": CHAT_MAX_CHARS,
        "context_length": MODEL.context_length, "vocab_size": MODEL.vocab_size,
        "seed": SEED,
    }
