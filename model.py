"""CMAT: Compressed Memory Attention Transformer.

The input is read in chunks. For each chunk, every layer:
  1. looks at nearby earlier tokens (local attention)
  2. looks at the memory of older chunks (cross attention)
  3. mixes the two with a gate
  4. shrinks its own output into a few memory vectors for later chunks

Copyright (c) 2026 Bharat Gusaiwal. All rights reserved.
"""
import math

import torch
import torch.nn as nn


class Gelu(nn.Module):
    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))


class LayerNorm(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(input_dim))
        self.shift = nn.Parameter(torch.zeros(input_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        variance = x.var(dim=-1, keepdim=True, unbiased=False)
        return self.scale * (x - mean) / torch.sqrt(variance + 1e-5) + self.shift


class Feedforward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg["emb_dim"]
        self.layers = nn.Sequential(nn.Linear(d, 4 * d), Gelu(), nn.Linear(4 * d, d))

    def forward(self, x):
        return self.layers(x)


def attend(queries, keys, values, dropout, mask=None):
    """Standard attention, used in all three places below."""
    scores = queries @ keys.transpose(-2, -1) / queries.shape[-1] ** 0.5
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    return dropout(torch.softmax(scores, dim=-1)) @ values


def build_local_causal_mask(num_tokens, window_size, device):
    """True where token i may look at token j: not in the future, not too far back."""
    i = torch.arange(num_tokens, device=device).unsqueeze(1)
    j = torch.arange(num_tokens, device=device).unsqueeze(0)
    return (j <= i) & (j > i - window_size)


class LocalCausalAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg["emb_dim"]
        self.num_heads = cfg["n_heads"]
        self.window_size = cfg["window_size"]
        self.qkv = nn.Linear(d, 3 * d, bias=cfg["qkv_bias"])
        self.out_proj = nn.Linear(d, d)
        self.dropout = nn.Dropout(cfg["dropout"])

    def forward(self, x):
        batch, tokens, d = x.shape
        # (batch, tokens, d) -> (batch, heads, tokens, head_dim)
        q, k, v = [
            part.view(batch, tokens, self.num_heads, -1).transpose(1, 2)
            for part in self.qkv(x).chunk(3, dim=-1)
        ]
        mask = build_local_causal_mask(tokens, self.window_size, x.device)
        out = attend(q, k, v, self.dropout, mask)
        return self.out_proj(out.transpose(1, 2).reshape(batch, tokens, d))


class MemoryCompressor(nn.Module):
    """A few learned queries summarise a whole chunk."""
    def __init__(self, cfg):
        super().__init__()
        d = cfg["emb_dim"]
        self.memory_queries = nn.Parameter(torch.randn(cfg["num_memory_tokens"], d) * 0.02)
        self.w_key = nn.Linear(d, d, bias=cfg["qkv_bias"])
        self.w_value = nn.Linear(d, d, bias=cfg["qkv_bias"])
        self.dropout = nn.Dropout(cfg["dropout"])

    def forward(self, chunk):
        queries = self.memory_queries.expand(chunk.shape[0], -1, -1)
        return attend(queries, self.w_key(chunk), self.w_value(chunk), self.dropout)


class MemoryCrossAttention(nn.Module):
    """The current chunk reads from the stored memory."""
    def __init__(self, cfg):
        super().__init__()
        d = cfg["emb_dim"]
        self.w_query = nn.Linear(d, d, bias=cfg["qkv_bias"])
        self.w_key = nn.Linear(d, d, bias=cfg["qkv_bias"])
        self.w_value = nn.Linear(d, d, bias=cfg["qkv_bias"])
        self.out_proj = nn.Linear(d, d)
        self.dropout = nn.Dropout(cfg["dropout"])

    def forward(self, x, memory):
        out = attend(self.w_query(x), self.w_key(memory), self.w_value(memory), self.dropout)
        return self.out_proj(out)


class GatedFusion(nn.Module):
    """gate near 1 = trust local attention, near 0 = trust memory."""
    def __init__(self, cfg):
        super().__init__()
        self.gate = nn.Linear(2 * cfg["emb_dim"], cfg["emb_dim"])

    def forward(self, local, memory):
        g = torch.sigmoid(self.gate(torch.cat([local, memory], dim=-1)))
        return g * local + (1 - g) * memory


class CMATBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.use_memory = cfg["use_memory"]
        self.use_gate = cfg["use_gate"]
        self.local_attention = LocalCausalAttention(cfg)
        if self.use_memory:
            self.memory_cross_attention = MemoryCrossAttention(cfg)
            self.memory_compressor = MemoryCompressor(cfg)
            if self.use_gate:
                self.gated_fusion = GatedFusion(cfg)
            self.norm2 = LayerNorm(cfg["emb_dim"])
        self.feedforward = Feedforward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm3 = LayerNorm(cfg["emb_dim"])
        self.dropout = nn.Dropout(cfg["dropout"])

    def forward(self, x, memory=None):
        out = self.local_attention(self.norm1(x))
        if self.use_memory and memory is not None:
            from_memory = self.memory_cross_attention(self.norm2(x), memory)
            if self.use_gate:
                out = self.gated_fusion(out, from_memory)
            else:
                out = 0.5 * (out + from_memory)
        x = x + self.dropout(out)
        x = x + self.dropout(self.feedforward(self.norm3(x)))
        new_memory = self.memory_compressor(x) if self.use_memory else None
        return x, new_memory


class CMATModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.ignore_memory = False  # set True to test what memory contributes
        self.token_embedding = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.position_embedding = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.dropout = nn.Dropout(cfg["dropout"])
        self.transformer_blocks = nn.ModuleList([CMATBlock(cfg) for _ in range(cfg["n_layers"])])
        self.Lnorm = LayerNorm(cfg["emb_dim"])
        self.output_layer = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, input_index):
        tokens = input_index.shape[1]
        if tokens > self.cfg["context_length"]:
            raise ValueError("input is longer than context_length")
        positions = torch.arange(tokens, device=input_index.device)
        x = self.dropout(self.token_embedding(input_index) + self.position_embedding(positions))

        memories = [[] for _ in self.transformer_blocks]  # one list per layer
        outputs = []
        for chunk in x.split(self.cfg["chunk_size"], dim=1):
            for layer, block in enumerate(self.transformer_blocks):
                recent = memories[layer][-self.cfg["max_memory_chunks"]:]
                memory = torch.cat(recent, dim=1) if recent and not self.ignore_memory else None
                chunk, new_memory = block(chunk, memory)
                if new_memory is not None:
                    memories[layer].append(new_memory)
            outputs.append(chunk)
        return self.output_layer(self.Lnorm(torch.cat(outputs, dim=1)))


def make_cmat_config(vocab_size, use_memory=True, use_gate=True):
    """Small setup that fits a 4 GB GPU."""
    return {
        "vocab_size": vocab_size, "context_length": 256, "emb_dim": 128,
        "n_heads": 4, "n_layers": 4, "dropout": 0.1, "qkv_bias": False,
        "chunk_size": 64, "window_size": 64,
        "num_memory_tokens": 8, "max_memory_chunks": 4,
        "use_memory": use_memory, "use_gate": use_gate,
    }
