#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Main entry for LLM-guided Semantic SB/FM recommendation."""

from __future__ import annotations

import argparse
from train import run_training


def parse_args():
    p = argparse.ArgumentParser(description="LLM-guided Semantic Schrödinger Bridge Flow Matching Rec")
    p.add_argument("--data_dir", required=True, help="Directory containing processed.pkl")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--semantic_dir", default=None, help="Directory containing item_sem_emb.npy/user_sem_emb.npy/user_prior_topm_llm.npy")
    p.add_argument("--source_prior_file", default="user_prior_topm_llm.npy")
    p.add_argument("--item_sem_file", default="item_sem_emb.npy")
    p.add_argument("--user_sem_file", default="user_sem_emb.npy")

    # Model
    p.add_argument("--max_seq_len", type=int, default=50)
    p.add_argument("--hidden_dim", type=int, default=128)
    p.add_argument("--num_heads", type=int, default=4)
    p.add_argument("--num_layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--no_tie_output", action="store_true")

    # Ablation
    p.add_argument("--sequence_only", action="store_true",
                   help="Ablation: only use Transformer sequence encoder with next-item CE; disable source/semantic/bridge/flow modules.")

    # SB/FM options
    p.add_argument("--bridge_type", choices=["straight", "semantic_midpoint"], default="straight",
                   help="straight is original X0->X1 bridge; semantic_midpoint uses X0->m_u->X1.")
    p.add_argument("--use_llm_condition", action="store_true",
                   help="Condition v_theta on user_sem_emb even when bridge_type=straight.")
    p.add_argument("--no_semantic_condition", action="store_true",
                   help="Ablation: keep semantic midpoint available but do not feed user_sem_emb to the velocity/bridge hidden network.")
    p.add_argument("--midpoint_mode", choices=["semantic", "random_vector", "random_item", "history_mean"], default="semantic",
                   help="Ablation for semantic_midpoint: semantic uses m_u^sem; random_vector/random_item/history_mean replace the midpoint source.")
    # Final improvement 1: recent-aware semantic midpoint.
    # This keeps the original semantic bridge, but replaces precomputed global user_sem_emb
    # with a time-decayed semantic average computed from the current prefix sequence.
    p.add_argument("--recent_sem_midpoint", action="store_true",
                   help="Use a recent-aware weighted item semantic average from the current sequence as r_u^sem instead of precomputed global user_sem_emb.")
    p.add_argument("--recent_sem_gamma", type=float, default=0.1,
                   help="Exponential time-decay rate for --recent_sem_midpoint; larger values focus more on recent items.")
    p.add_argument("--source_policy", choices=["uniform", "sb_kernel"], default="sb_kernel",
                   help="sb_kernel samples training X0 by LLM semantic reference kernel K_u(X0,X1).")
    p.add_argument("--source_candidate_m", type=int, default=100)
    p.add_argument("--sb_ref_epsilon", type=float, default=0.2)
    p.add_argument("--sb_user_gamma", type=float, default=0.5)

    # Training
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--eval_batch_size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--lambda_flow", type=float, default=0.1)
    # Final improvement 2: auxiliary sequence recommendation loss.
    # This preserves the flow endpoint CE as the main generative objective and adds
    # a direct Transformer next-item CE term weighted by lambda_seq.
    p.add_argument("--aux_seq_loss", action="store_true",
                   help="Add auxiliary sequence CE loss while keeping flow endpoint CE as the main generative loss.")
    p.add_argument("--lambda_seq", type=float, default=0.1,
                   help="Weight of auxiliary sequence CE loss when --aux_seq_loss is enabled.")
    p.add_argument("--flow_loss_type", choices=["mse", "mse_norm", "cosine"], default="mse_norm")
    p.add_argument("--no_detach_flow_target", action="store_true")
    p.add_argument("--grad_clip", type=float, default=5.0)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--min_prefix_len", type=int, default=1)
    p.add_argument("--max_samples_per_user", type=int, default=0)
    p.add_argument("--scheduler", choices=["linear", "quadratic", "cubic"], default="cubic")
    p.add_argument("--train_flow_steps", type=int, default=2,
                   help="Euler steps from sampled z_t to t=1 for endpoint CE. Use 2 or 4 for semantic_midpoint.")

    # Evaluation
    p.add_argument("--ks", type=int, nargs="+", default=[5, 10, 20, 50])
    p.add_argument("--main_metric", type=str, default="NDCG@10")
    p.add_argument("--eval_num_sources", type=int, default=8)
    p.add_argument("--no_mask_history", action="store_true")
    p.add_argument("--infer_mode", choices=["flow", "ce", "hybrid"], default="flow")
    p.add_argument("--flow_steps", type=int, default=2,
                   help="Euler steps at inference. Use >=2 for semantic_midpoint.")
    p.add_argument("--hybrid_alpha", type=float, default=0.2)
    p.add_argument("--source_agg", choices=["mean", "max"], default="mean")

    # Runtime
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=2025)
    return p.parse_args()


if __name__ == "__main__":
    run_training(parse_args())
