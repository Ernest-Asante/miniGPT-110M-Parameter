"""Decoder-only Transformer with GQA, RoPE, document masking, and SwiGLU."""

import math

import torch
from torch import nn
from torch.nn import functional as F

import config

KV = tuple[torch.Tensor, torch.Tensor]


def _doc_mask_and_positions(
    input_ids: torch.Tensor, bos_token_id: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build per-document IDs, reset RoPE positions, and a causal block-diagonal mask."""
    batch, length = input_ids.shape
    device = input_ids.device
    doc_starts = input_ids == bos_token_id
    doc_ids = doc_starts.to(torch.long).cumsum(dim=-1)
    pos = torch.arange(length, device=device).expand(batch, length)
    reset_pos = torch.where(doc_starts, pos, torch.zeros_like(pos))
    position_ids = pos - reset_pos.cummax(dim=-1).values
    same_doc = doc_ids[:, :, None] == doc_ids[:, None, :]
    causal = pos[:, None, :] <= pos[:, :, None]
    attn_mask = (same_doc & causal).unsqueeze(1)
    return doc_ids, position_ids, attn_mask


class CausalAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        cfg = config.MODEL
        if cfg.width % cfg.heads or cfg.heads % cfg.kv_heads:
            raise ValueError("Width and head counts must divide evenly.")
        self.heads = cfg.heads
        self.kv_heads = cfg.kv_heads
        self.head_dim = cfg.width // cfg.heads
        if self.head_dim % 2:
            raise ValueError("RoPE requires an even head dimension.")
        self.q = nn.Linear(cfg.width, cfg.width, bias=False)
        self.k = nn.Linear(cfg.width, cfg.kv_heads * self.head_dim, bias=False)
        self.v = nn.Linear(cfg.width, cfg.kv_heads * self.head_dim, bias=False)
        self.out = nn.Linear(cfg.width, cfg.width, bias=False)

    @staticmethod
    def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        first, second = x.chunk(2, dim=-1)
        return torch.cat((first * cos - second * sin, first * sin + second * cos), dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past: KV | None = None,
        return_cache: bool = False,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, KV | None]:
        batch, length, width = x.shape
        q = self.q(x).view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        k = self.k(x).view(batch, length, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v(x).view(batch, length, self.kv_heads, self.head_dim).transpose(1, 2)
        if cos.ndim == 2:
            cos_b, sin_b = cos[None, None], sin[None, None]
        else:
            cos_b, sin_b = cos[:, None], sin[:, None]
        q = self.rotate(q, cos_b, sin_b)
        k = self.rotate(k, cos_b, sin_b)
        past_length = 0 if past is None else past[0].size(2)
        if past is not None:
            k = torch.cat((past[0], k), dim=2)
            v = torch.cat((past[1], v), dim=2)
        cache = (k, v) if return_cache else None
        # Explicit expansion works on MPS versions without native GQA kernels.
        repeats = self.heads // self.kv_heads
        keys = k.repeat_interleave(repeats, dim=1)
        values = v.repeat_interleave(repeats, dim=1)
        if attn_mask is not None:
            y = F.scaled_dot_product_attention(q, keys, values, attn_mask=attn_mask)
        elif past_length and length > 1:
            query_pos = past_length + torch.arange(length, device=x.device)
            key_pos = torch.arange(k.size(2), device=x.device)
            mask = key_pos[None, :] <= query_pos[:, None]
            y = F.scaled_dot_product_attention(q, keys, values, attn_mask=mask)
        else:
            # A single cached query can see every key in its cache.
            y = F.scaled_dot_product_attention(q, keys, values, is_causal=not past_length)
        y = y.transpose(1, 2).contiguous().view(batch, length, width)
        return self.out(y), cache


class SwiGLU(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        cfg = config.MODEL
        self.gate = nn.Linear(cfg.width, cfg.mlp_hidden, bias=False)
        self.up = nn.Linear(cfg.width, cfg.mlp_hidden, bias=False)
        self.down = nn.Linear(cfg.mlp_hidden, cfg.width, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class DecoderBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        cfg = config.MODEL
        self.attention_norm = nn.RMSNorm(cfg.width, eps=cfg.norm_eps)
        self.attention = CausalAttention()
        self.ffn_norm = nn.RMSNorm(cfg.width, eps=cfg.norm_eps)
        self.ffn = SwiGLU()

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past: KV | None = None,
        return_cache: bool = False,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, KV | None]:
        y, cache = self.attention(self.attention_norm(x), cos, sin, past, return_cache, attn_mask)
        x = x + y
        return x + self.ffn(self.ffn_norm(x)), cache


class MiniGPT(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        cfg = config.MODEL
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.width)
        self.blocks = nn.ModuleList(DecoderBlock() for _ in range(cfg.layers))
        self.final_norm = nn.RMSNorm(cfg.width, eps=cfg.norm_eps)
        dim = cfg.width // cfg.heads
        frequencies = 1.0 / (cfg.rope_theta ** (torch.arange(0, dim, 2).float() / dim))
        angles = torch.outer(torch.arange(cfg.context_length).float(), frequencies)
        self.register_buffer("rope_cos", angles.cos(), persistent=False)
        self.register_buffer("rope_sin", angles.sin(), persistent=False)
        self.apply(self._initialize)
        with torch.no_grad():
            scale = 1.0 / math.sqrt(2 * cfg.layers)
            for block in self.blocks:
                block.attention.out.weight.mul_(scale)
                block.ffn.down.weight.mul_(scale)

    @staticmethod
    def _initialize(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)

    def _rope_slice(
        self, offset: int, length: int, position_ids: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if position_ids is None:
            end = offset + length
            return self.rope_cos[offset:end], self.rope_sin[offset:end]
        return self.rope_cos[position_ids], self.rope_sin[position_ids]

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        past_key_values: list[KV] | None = None,
        return_cache: bool = False,
        logits_to_keep: int = 0,
        bos_token_id: int | None = None,
    ):
        if input_ids.ndim != 2 or input_ids.size(1) == 0:
            raise ValueError("input_ids must have nonempty [batch, sequence] shape.")
        if targets is not None and (past_key_values is not None or logits_to_keep):
            raise ValueError("Training requires full logits and no cached keys.")
        if past_key_values is not None and len(past_key_values) != len(self.blocks):
            raise ValueError("Cache must contain one key/value pair per decoder layer.")
        offset = 0 if past_key_values is None else past_key_values[0][0].size(2)
        seq_len = input_ids.size(1)
        end = offset + seq_len
        if end > config.MODEL.context_length:
            raise ValueError("Context length exceeded.")

        position_ids = attn_mask = None
        if bos_token_id is not None and past_key_values is None and seq_len > 1:
            if (input_ids[:, 1:] == bos_token_id).any():
                _, position_ids, attn_mask = _doc_mask_and_positions(input_ids, bos_token_id)

        cos, sin = self._rope_slice(offset, seq_len, position_ids)
        x = self.token_embedding(input_ids)
        caches = []
        for index, block in enumerate(self.blocks):
            past = None if past_key_values is None else past_key_values[index]
            x, cache = block(x, cos, sin, past, return_cache, attn_mask)
            if return_cache:
                caches.append(cache)
        hidden = self.final_norm(x if not logits_to_keep else x[:, -logits_to_keep:])
        logits = F.linear(hidden, self.token_embedding.weight)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, config.MODEL.vocab_size), targets.reshape(-1))
        if return_cache:
            return logits, loss, caches
        return logits, loss


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
