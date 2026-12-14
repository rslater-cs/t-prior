"""Decoder-only transformer with a globally learned prior-token memory."""
from __future__ import annotations

import torch
from torch import nn


class PriorAttentionBlock(nn.Module):
    """Queries come from x; keys/values include x optionally and the learned prior."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1,
                 mlp_ratio: int = 4, attn_include_x: bool = True):
        super().__init__()
        self.norm_attn = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm_mlp = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, mlp_ratio * d_model),
            nn.GELU(),
            nn.Linear(mlp_ratio * d_model, d_model),
            nn.Dropout(dropout),
        )
        self.dropout = nn.Dropout(dropout)
        self.attn_include_x = attn_include_x
        self.capture_attention = False
        self.last_attention_weights: torch.Tensor | None = None

    def forward(self, x: torch.Tensor, prior: torch.Tensor) -> torch.Tensor:
        # x: [B,T,D], prior: [B,S,D]
        b, t, _ = x.shape
        q = self.norm_attn(x)
        if self.attn_include_x:
            s = prior.shape[1]
            memory = torch.cat((q, prior), dim=1)
            # Current-sequence keys are causal. All learned-prior keys are visible.
            attn_mask = torch.zeros((t, t + s), dtype=torch.bool, device=x.device)
            attn_mask[:, :t] = torch.triu(
                torch.ones((t, t), dtype=torch.bool, device=x.device), diagonal=1
            )
        else:
            memory = prior
            attn_mask = None

        attended, weights = self.attn(
            query=q,
            key=memory,
            value=memory,
            attn_mask=attn_mask,
            need_weights=self.capture_attention,
            average_attn_weights=False,
        )
        self.last_attention_weights = (
            weights.detach() if self.capture_attention else None
        )
        x = x + self.dropout(attended)
        x = x + self.mlp(self.norm_mlp(x))
        return x


class PriorTransformer(nn.Module):
    """Text transformer with one shared, learned prior sequence.

    The prior is a trainable parameter of shape [prior_len, d_model]. It is
    shared across examples and is visible to every query in every block.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        n_blocks: int = 4,
        n_heads: int = 4,
        max_seq_len: int = 256,
        max_prior_len: int = 64,
        dropout: float = 0.1,
        tie_weights: bool = True,
        attn_include_x: bool = True,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if max_prior_len < 1:
            raise ValueError("max_prior_len must be at least 1")

        self.max_seq_len = max_seq_len
        self.max_prior_len = max_prior_len
        self.d_model = d_model
        self.attn_include_x = attn_include_x

        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        # This is the actual learned prior memory, not token IDs or text.
        self.prior_tokens = nn.Parameter(torch.empty(max_prior_len, d_model))
        nn.init.normal_(self.prior_tokens, mean=0.0, std=0.02)

        self.embedding_dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            PriorAttentionBlock(d_model, n_heads, dropout, attn_include_x=attn_include_x)
            for _ in range(n_blocks)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        if tie_weights:
            self.lm_head.weight = self.token_embedding.weight

    def get_prior(self, batch_size: int, prior_override: torch.Tensor | None = None):
        """Return prior as [B,S,D]. An override is intended for analysis."""
        prior = self.prior_tokens if prior_override is None else prior_override
        if prior.ndim == 2:
            prior = prior.unsqueeze(0)
        if prior.ndim != 3:
            raise ValueError("prior override must have shape [S,D] or [B,S,D]")
        if prior.shape[-1] != self.d_model:
            raise ValueError(
                f"prior feature dimension {prior.shape[-1]} != d_model {self.d_model}"
            )
        if prior.shape[1] > self.max_prior_len:
            raise ValueError(
                f"prior length {prior.shape[1]} exceeds max_prior_len={self.max_prior_len}"
            )
        if prior.shape[0] not in (1, batch_size):
            raise ValueError("prior batch dimension must be 1 or match input batch")
        return prior.expand(batch_size, -1, -1)

    def forward(
        self,
        input_ids: torch.Tensor,
        prior_override: torch.Tensor | None = None,
        return_hidden: bool = False,
    ) -> torch.Tensor:
        """Return logits [B,T,V], or final hidden states [B,T,D]."""
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [B,T]")
        b, t = input_ids.shape
        if t < 1:
            raise ValueError("input sequence must contain at least one token")
        if t > self.max_seq_len:
            raise ValueError(f"input length {t} exceeds max_seq_len={self.max_seq_len}")

        positions = torch.arange(t, device=input_ids.device)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)[None, :, :]
        x = self.embedding_dropout(x)

        prior = self.get_prior(b, prior_override).to(device=x.device, dtype=x.dtype)
        for block in self.blocks:
            x = block(x, prior)

        hidden = self.final_norm(x)
        return hidden if return_hidden else self.lm_head(hidden)
