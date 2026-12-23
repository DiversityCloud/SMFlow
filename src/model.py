#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""LLM-guided Semantic SB/FM model.

Two added mechanisms:
1) LLM/Semantic condition: v_theta(z_t, t, S_u, r_u).
2) Semantic midpoint bridge: X0 -> m_u -> X1, where m_u = Proj(r_u).
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class TimeEmbedding(nn.Module):
    def __init__(self, dim: int, max_period: int = 10000):
        super().__init__()
        self.dim = dim
        self.max_period = max_period
        self.proj = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        if t.dim() == 2:
            t = t.squeeze(-1)
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(self.max_period)
            * torch.arange(0, half, device=t.device).float()
            / max(half, 1)
        )
        args = t[:, None].float() * freqs[None, :]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return self.proj(emb)


class SASRecEncoder(nn.Module):
    def __init__(
        self,
        num_items: int,
        hidden_dim: int = 128,
        max_seq_len: int = 50,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.2,
        pad_id: int = 0,
    ):
        super().__init__()
        self.num_items = num_items
        self.mask_id = num_items + 1
        self.pad_id = pad_id
        self.hidden_dim = hidden_dim
        self.max_seq_len = max_seq_len
        self.item_emb = nn.Embedding(num_items + 2, hidden_dim, padding_idx=pad_id)
        self.pos_emb = nn.Embedding(max_seq_len, hidden_dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_dim)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.item_emb.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.item_emb.weight[self.pad_id].fill_(0.0)
        nn.init.normal_(self.pos_emb.weight, mean=0.0, std=0.02)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = seq.shape
        pos = torch.arange(seq_len, device=seq.device).unsqueeze(0).expand(bsz, -1)
        x = self.item_emb(seq) + self.pos_emb(pos)
        x = self.dropout(x)
        key_padding_mask = seq.eq(self.pad_id)
        h = self.encoder(x, src_key_padding_mask=key_padding_mask)
        h = self.norm(h)
        lengths = (~key_padding_mask).sum(dim=1).clamp(min=1)
        idx = (lengths - 1).view(-1, 1, 1).expand(-1, 1, h.size(-1))
        return h.gather(1, idx).squeeze(1)


class RDSBRec(nn.Module):
    """Review/LLM-anchored discrete bridge flow recommendation model."""

    def __init__(
        self,
        num_items: int,
        hidden_dim: int = 128,
        max_seq_len: int = 50,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.2,
        pad_id: int = 0,
        tie_output: bool = True,
        use_flow_head: bool = True,
        sem_dim: int = 0,
        use_semantic_condition: bool = False,
        use_semantic_midpoint: bool = False,
    ):
        super().__init__()
        self.num_items = num_items
        self.mask_id = num_items + 1
        self.pad_id = pad_id
        self.hidden_dim = hidden_dim
        self.tie_output = tie_output
        self.use_flow_head = use_flow_head
        self.sem_dim = int(sem_dim or 0)
        self.use_semantic_condition = bool(use_semantic_condition and self.sem_dim > 0)
        self.use_semantic_midpoint = bool(use_semantic_midpoint and self.sem_dim > 0)

        self.seq_encoder = SASRecEncoder(
            num_items=num_items,
            hidden_dim=hidden_dim,
            max_seq_len=max_seq_len,
            num_heads=num_heads,
            num_layers=num_layers,
            dropout=dropout,
            pad_id=pad_id,
        )
        self.time_emb = TimeEmbedding(hidden_dim)
        self.xt_proj = nn.Linear(hidden_dim, hidden_dim)
        self.cond_proj = nn.Linear(hidden_dim, hidden_dim)

        bridge_in = hidden_dim * 3
        if self.use_semantic_condition:
            self.sem_proj = nn.Sequential(
                nn.Linear(self.sem_dim, hidden_dim),
                nn.GELU(),
                nn.LayerNorm(hidden_dim),
            )
            bridge_in += hidden_dim
        else:
            self.sem_proj = None

        if self.use_semantic_midpoint:
            self.mid_proj = nn.Sequential(
                nn.Linear(self.sem_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
            )
        else:
            self.mid_proj = None

        self.bridge_mlp = nn.Sequential(
            nn.Linear(bridge_in, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        if not tie_output:
            self.target_head = nn.Linear(hidden_dim, num_items + 1)
        if use_flow_head:
            self.flow_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
            )

    @property
    def item_emb(self) -> nn.Embedding:
        return self.seq_encoder.item_emb

    def encode_user(self, seq: torch.Tensor) -> torch.Tensor:
        return self.seq_encoder(seq)

    def semantic_midpoint(self, user_sem_emb: torch.Tensor) -> torch.Tensor:
        if self.mid_proj is None:
            raise ValueError("Semantic midpoint is disabled or sem_dim=0.")
        return self.mid_proj(user_sem_emb.float())

    def bridge_hidden(
        self,
        seq: torch.Tensor,
        xt: Optional[torch.Tensor],
        t: torch.Tensor,
        xt_emb: Optional[torch.Tensor] = None,
        user_sem_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h_user = self.encode_user(seq)
        if xt_emb is None:
            if xt is None:
                raise ValueError("Either xt or xt_emb must be provided.")
            h_xt_raw = self.item_emb(xt)
        else:
            h_xt_raw = xt_emb
        h_xt = self.xt_proj(h_xt_raw)
        h_t = self.time_emb(t)
        h_user = self.cond_proj(h_user)
        parts = [h_xt, h_t, h_user]
        if self.sem_proj is not None:
            if user_sem_emb is None:
                h_sem = torch.zeros_like(h_user)
            else:
                h_sem = self.sem_proj(user_sem_emb.float())
            parts.append(h_sem)
        return self.bridge_mlp(torch.cat(parts, dim=-1))

    def target_logits_from_hidden(self, z: torch.Tensor) -> torch.Tensor:
        if self.tie_output:
            weight = self.item_emb.weight[: self.num_items + 1]
            logits = z @ weight.t()
        else:
            logits = self.target_head(z)
        logits[:, 0] = -1e9
        return logits

    def sequence_logits(self, seq: torch.Tensor) -> torch.Tensor:
        """Pure Transformer/SASRec-style next-item logits for sequence-only ablation."""
        h_user = self.encode_user(seq)
        return self.target_logits_from_hidden(h_user)

    def forward(
        self,
        seq: torch.Tensor,
        xt: Optional[torch.Tensor],
        t: torch.Tensor,
        xt_emb: Optional[torch.Tensor] = None,
        user_sem_emb: Optional[torch.Tensor] = None,
        return_flow: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        z = self.bridge_hidden(seq, xt, t, xt_emb=xt_emb, user_sem_emb=user_sem_emb)
        logits = self.target_logits_from_hidden(z)
        flow_pred = self.flow_head(z) if (return_flow and self.use_flow_head) else None
        return logits, flow_pred

    @torch.no_grad()
    def recommend_logits(
        self,
        seq: torch.Tensor,
        source_items: torch.Tensor,
        user_sem_emb: Optional[torch.Tensor] = None,
        t0: float = 0.0,
        infer_mode: str = "flow",
        flow_steps: int = 1,
        hybrid_alpha: float = 0.2,
        source_agg: str = "mean",
    ) -> torch.Tensor:
        if source_items.dim() == 1:
            source_items = source_items.unsqueeze(1)
        infer_mode = infer_mode.lower()
        if infer_mode not in {"flow", "ce", "hybrid"}:
            raise ValueError(f"Unknown infer_mode={infer_mode}")
        if infer_mode in {"flow", "hybrid"} and not self.use_flow_head:
            raise ValueError("Flow inference requested, but use_flow_head=False.")

        bsz, nsrc = source_items.shape
        seq_rep = seq.unsqueeze(1).expand(-1, nsrc, -1).reshape(bsz * nsrc, -1)
        xt = source_items.reshape(-1)
        device = seq.device
        sem_rep = None
        if user_sem_emb is not None:
            sem_rep = user_sem_emb.unsqueeze(1).expand(-1, nsrc, -1).reshape(bsz * nsrc, -1)

        ce_logits = None
        if infer_mode in {"ce", "hybrid"}:
            t = torch.full((bsz * nsrc,), t0, device=device, dtype=torch.float32)
            ce_logits, _ = self.forward(seq_rep, xt, t, user_sem_emb=sem_rep, return_flow=False)
            ce_logits = ce_logits.view(bsz, nsrc, -1)

        flow_logits = None
        if infer_mode in {"flow", "hybrid"}:
            z = self.item_emb(xt)
            steps = max(1, int(flow_steps))
            dt = 1.0 / float(steps)
            for k in range(steps):
                tk = k / float(steps)
                t = torch.full((bsz * nsrc,), tk, device=device, dtype=torch.float32)
                h = self.bridge_hidden(seq_rep, xt=None, t=t, xt_emb=z, user_sem_emb=sem_rep)
                v = self.flow_head(h)
                z = z + dt * v
            weight = self.item_emb.weight[: self.num_items + 1]
            flow_logits = z @ weight.t()
            flow_logits[:, 0] = -1e9
            flow_logits = flow_logits.view(bsz, nsrc, -1)

        if infer_mode == "flow":
            logits_by_source = flow_logits
        elif infer_mode == "ce":
            logits_by_source = ce_logits
        else:
            logits_by_source = flow_logits + float(hybrid_alpha) * ce_logits

        if source_agg == "max":
            logits = logits_by_source.max(dim=1).values
        else:
            logits = logits_by_source.mean(dim=1)
        logits[:, 0] = -1e9
        return logits
