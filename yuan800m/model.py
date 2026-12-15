"""Llama-style decoder implemented from scratch.

Tensor names match Hugging Face ``LlamaForCausalLM`` so the checkpoint can be
converted to GGUF with llama.cpp. Rotary embeddings use the Llama "half"
layout (first half of the head rotated against the second half) and
``rope_theta``, which is what llama.cpp applies when it loads this GGUF.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import YuanConfig


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # query/key: [batch, heads, seq, head_dim]
    # cos/sin:   [batch, seq, head_dim]
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    query = (query * cos) + (rotate_half(query) * sin)
    key = (key * cos) + (rotate_half(key) * sin)
    return query, key


def repeat_kv(hidden: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden
    batch, kv_heads, seq, head_dim = hidden.shape
    hidden = hidden[:, :, None, :, :].expand(batch, kv_heads, n_rep, seq, head_dim)
    return hidden.reshape(batch, kv_heads * n_rep, seq, head_dim)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f = x.float()
        variance = x_f.pow(2).mean(dim=-1, keepdim=True)
        x_f = x_f * torch.rsqrt(variance + self.eps)
        return (x_f * self.weight.float()).to(orig_dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, config: YuanConfig) -> None:
        super().__init__()
        self.head_dim = config.head_dim
        self.rope_theta = config.rope_theta

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Recomputed in fp32 so casting the module to bf16 does not quantize frequencies.
        inv_freq = 1.0 / (
            self.rope_theta
            ** (
                torch.arange(0, self.head_dim, 2, device=x.device, dtype=torch.float32)
                / self.head_dim
            )
        )
        # [1, head_dim/2, 1] @ [batch, 1, seq] -> [batch, head_dim/2, seq]
        freqs = torch.matmul(inv_freq[None, :, None], position_ids[:, None, :].float())
        emb = torch.cat((freqs, freqs), dim=1).transpose(1, 2)
        cos = emb.cos().to(dtype=x.dtype)
        sin = emb.sin().to(dtype=x.dtype)
        return cos, sin


class CausalSelfAttention(nn.Module):
    def __init__(self, config: YuanConfig) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.num_kv_groups = config.num_key_value_groups
        self.scale = self.head_dim ** -0.5
        kv_dim = self.num_kv_heads * self.head_dim
        q_dim = self.num_heads * self.head_dim
        self.q_proj = nn.Linear(config.hidden_size, q_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, kv_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, kv_dim, bias=False)
        self.o_proj = nn.Linear(q_dim, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        batch, seq, _ = x.shape
        query = self.q_proj(x).view(batch, seq, self.num_heads, self.head_dim).transpose(1, 2)
        key = self.k_proj(x).view(batch, seq, self.num_kv_heads, self.head_dim).transpose(1, 2)
        value = self.v_proj(x).view(batch, seq, self.num_kv_heads, self.head_dim).transpose(1, 2)
        query, key = apply_rotary_pos_emb(query, key, cos, sin)
        key = repeat_kv(key, self.num_kv_groups)
        value = repeat_kv(value, self.num_kv_groups)

        scores = torch.matmul(query, key.transpose(-2, -1)) * self.scale
        scores = scores.float()
        causal = torch.triu(
            torch.ones(seq, seq, device=x.device, dtype=torch.bool),
            diagonal=1,
        )
        scores = scores.masked_fill(causal, float("-inf"))
        probs = torch.softmax(scores, dim=-1).to(dtype=query.dtype)
        out = torch.matmul(probs, value)
        out = out.transpose(1, 2).contiguous().view(batch, seq, -1)
        return self.o_proj(out)


class MLP(nn.Module):
    def __init__(self, config: YuanConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, config: YuanConfig) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = CausalSelfAttention(config)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), cos, sin)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class YuanModel(nn.Module):
    def __init__(self, config: YuanConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(Block(config) for _ in range(config.num_hidden_layers))
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary = RotaryEmbedding(config)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        batch, seq = input_ids.shape
        hidden = self.embed_tokens(input_ids)
        position_ids = torch.arange(seq, device=input_ids.device).unsqueeze(0).expand(batch, -1)
        cos, sin = self.rotary(hidden, position_ids)
        for layer in self.layers:
            hidden = layer(hidden, cos, sin)
        return self.norm(hidden)


class YuanForCausalLM(nn.Module):
    def __init__(self, config: YuanConfig) -> None:
        super().__init__()
        self.config = config
        self.model = YuanModel(config)
        self.lm_head: nn.Linear | None
        if config.tie_word_embeddings:
            self.lm_head = None
        else:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for name, param in self.named_parameters():
            if param.ndim == 1:
                nn.init.ones_(param)
            else:
                nn.init.normal_(param, mean=0.0, std=0.02)
        residual_std = 0.02 / math.sqrt(2 * self.config.num_hidden_layers)
        for layer in self.model.layers:
            nn.init.normal_(layer.self_attn.o_proj.weight, mean=0.0, std=residual_std)
            nn.init.normal_(layer.mlp.down_proj.weight, mean=0.0, std=residual_std)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        hidden = self.model(input_ids)
        if self.config.tie_word_embeddings:
            return F.linear(hidden, self.model.embed_tokens.weight)
        assert self.lm_head is not None
        return self.lm_head(hidden)

    def hf_state_dict(self) -> dict[str, torch.Tensor]:
        """State dict with an explicit ``lm_head.weight`` for Hugging Face."""
        state = self.state_dict()
        if self.config.tie_word_embeddings:
            state["lm_head.weight"] = self.model.embed_tokens.weight.detach().clone()
        return state

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        eos_token_id: int | None = None,
        temperature: float = 0.0,
        top_k: int = 0,
    ) -> torch.Tensor:
        self.eval()
        generated = input_ids
        finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        for _ in range(max_new_tokens):
            context = generated[:, -self.config.max_position_embeddings :]
            logits = self.forward(context)[:, -1, :].float()
            if temperature <= 0:
                next_id = logits.argmax(dim=-1)
            else:
                logits = logits / temperature
                if top_k > 0:
                    cutoff = torch.topk(logits, k=min(top_k, logits.shape[-1])).values[:, -1]
                    logits = logits.masked_fill(logits < cutoff.unsqueeze(-1), float("-inf"))
                next_id = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1).squeeze(-1)
            if eos_token_id is not None:
                next_id = torch.where(finished, torch.full_like(next_id, eos_token_id), next_id)
                finished = finished | next_id.eq(eos_token_id)
            generated = torch.cat([generated, next_id.unsqueeze(-1)], dim=1)
            if eos_token_id is not None and bool(finished.all()):
                break
        return generated
