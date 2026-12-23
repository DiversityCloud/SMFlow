#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Training utilities for LLM-guided Semantic SB/FM Rec.

Implemented schemes:
- Scheme 2: LLM-defined semantic SB reference kernel for training source sampling.
- Scheme 4: LLM semantic intermediate bridge X0 -> m_u -> X1.
"""

from __future__ import annotations

import json
import os
import pickle
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from model import RDSBRec


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def left_pad(seq: List[int], max_len: int, pad_id: int = 0) -> List[int]:
    seq = seq[-max_len:]
    return [pad_id] * (max_len - len(seq)) + seq


def kappa_tensor(t: torch.Tensor, scheduler: str = "linear") -> torch.Tensor:
    if scheduler == "quadratic":
        return t * t
    if scheduler == "cubic":
        return -2.0 * t ** 3 + 3.0 * t ** 2
    return t


def l2_normalize_np(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = x.astype(np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), eps)


@dataclass
class DataBundle:
    processed: dict
    source_prior_topm: np.ndarray
    user_sem_emb: Optional[np.ndarray]
    item_sem_emb: Optional[np.ndarray]


def load_data(args) -> DataBundle:
    with open(os.path.join(args.data_dir, "processed.pkl"), "rb") as f:
        processed = pickle.load(f)
    num_users = int(processed["num_users"])
    num_items = int(processed["num_items"])

    prior_name = args.source_prior_file or "user_prior_topm_llm.npy"
    prior_path = prior_name if os.path.isabs(prior_name) else os.path.join(args.semantic_dir or args.data_dir, prior_name)
    if not os.path.exists(prior_path):
        prior_path = os.path.join(args.data_dir, "user_prior_topm.npy")
    if os.path.exists(prior_path):
        source_prior = np.load(prior_path)
    else:
        rng = np.random.default_rng(args.seed)
        source_prior = rng.integers(1, num_items + 1, size=(num_users + 1, 100), dtype=np.int64)

    semantic_dir = args.semantic_dir or args.data_dir
    user_sem = None
    item_sem = None
    user_path = os.path.join(semantic_dir, args.user_sem_file)
    item_path = os.path.join(semantic_dir, args.item_sem_file)
    if os.path.exists(user_path):
        user_sem = l2_normalize_np(np.load(user_path))
    if os.path.exists(item_path):
        item_sem = l2_normalize_np(np.load(item_path))

    return DataBundle(processed, source_prior, user_sem, item_sem)


class BridgeTrainDataset(Dataset):
    def __init__(
        self,
        train_seq: Dict[int, List[int]],
        source_prior_topm: np.ndarray,
        num_items: int,
        max_seq_len: int,
        min_prefix_len: int = 1,
        max_samples_per_user: int = 0,
        seed: int = 2025,
        source_policy: str = "uniform",
        item_sem_emb: Optional[np.ndarray] = None,
        user_sem_emb: Optional[np.ndarray] = None,
        source_candidate_m: int = 100,
        sb_ref_epsilon: float = 0.2,
        sb_user_gamma: float = 0.5,
    ):
        self.train_seq = train_seq
        self.source_prior_topm = source_prior_topm
        self.num_items = int(num_items)
        self.mask_id = self.num_items + 1
        self.max_seq_len = max_seq_len
        self.min_prefix_len = min_prefix_len
        self.rng = random.Random(seed)
        self.source_policy = source_policy
        self.item_sem_emb = item_sem_emb
        self.user_sem_emb = user_sem_emb
        self.source_candidate_m = int(source_candidate_m)
        self.sb_ref_epsilon = float(sb_ref_epsilon)
        self.sb_user_gamma = float(sb_user_gamma)

        self.samples: List[Tuple[int, List[int], int]] = []
        for u, seq in train_seq.items():
            if len(seq) <= min_prefix_len:
                continue
            positions = list(range(min_prefix_len, len(seq)))
            if max_samples_per_user and len(positions) > max_samples_per_user:
                positions = self.rng.sample(positions, max_samples_per_user)
                positions.sort()
            for p in positions:
                self.samples.append((int(u), seq[:p], int(seq[p])))

    def __len__(self):
        return len(self.samples)

    def _valid_candidates(self, user: int, target: int) -> List[int]:
        prior = self.source_prior_topm[user] if user < len(self.source_prior_topm) else []
        out = []
        for s in prior[: self.source_candidate_m]:
            s = int(s)
            if 1 <= s <= self.num_items and s != target:
                out.append(s)
        if out:
            return out
        return [x for x in [random.randint(1, self.num_items) for _ in range(20)] if x != target] or [1]

    def sample_source(self, user: int, target: int, prefix: Optional[List[int]] = None) -> int:
        candidates = self._valid_candidates(user, target)
        if self.source_policy != "sb_kernel" or self.item_sem_emb is None:
            return int(random.choice(candidates))

        cand = np.asarray(candidates, dtype=np.int64)
        target_emb = self.item_sem_emb[target]
        cand_emb = self.item_sem_emb[cand]
        # Semantic reference kernel: K_u(i, j) ∝ exp(-(1-cos(i,j))/eps + gamma*cos(r_u,i)).
        sim_it = cand_emb @ target_emb
        logits = -(1.0 - sim_it) / max(self.sb_ref_epsilon, 1e-6)
        if self.user_sem_emb is not None and user < len(self.user_sem_emb):
            logits = logits + self.sb_user_gamma * (cand_emb @ self.user_sem_emb[user])
        logits = logits - logits.max()
        prob = np.exp(logits)
        prob = prob / max(prob.sum(), 1e-12)
        return int(np.random.choice(cand, p=prob))

    def __getitem__(self, idx: int):
        user, prefix, target = self.samples[idx]
        source = self.sample_source(user, target, prefix)
        t = random.random()
        return {
            "user": torch.tensor(user, dtype=torch.long),
            "seq": torch.tensor(left_pad(prefix, self.max_seq_len), dtype=torch.long),
            "target": torch.tensor(target, dtype=torch.long),
            "source": torch.tensor(source, dtype=torch.long),
            "t": torch.tensor(t, dtype=torch.float32),
        }


class EvalDataset(Dataset):
    def __init__(self, train_seq, val_item, test_item, split: str, max_seq_len: int):
        self.examples = []
        self.max_seq_len = max_seq_len
        for u in sorted(train_seq.keys()):
            tr = train_seq[u]
            if u not in val_item or u not in test_item:
                continue
            if split == "val":
                seq, target, seen = tr, val_item[u], set(tr)
            elif split == "test":
                seq, target, seen = tr + [val_item[u]], test_item[u], set(tr + [val_item[u]])
            else:
                raise ValueError(split)
            self.examples.append((int(u), list(seq), int(target), seen))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx: int):
        u, seq, target, seen = self.examples[idx]
        return {
            "user": torch.tensor(u, dtype=torch.long),
            "seq": torch.tensor(left_pad(seq, self.max_seq_len), dtype=torch.long),
            "target": torch.tensor(target, dtype=torch.long),
            "seen": torch.tensor(sorted(seen), dtype=torch.long),
        }


def eval_collate(batch):
    return {
        "user": torch.stack([b["user"] for b in batch]),
        "seq": torch.stack([b["seq"] for b in batch]),
        "target": torch.stack([b["target"] for b in batch]),
        "seen": [b["seen"] for b in batch],
    }


def compute_metrics_from_ranks(ranks: List[int], ks: List[int]) -> Dict[str, float]:
    out = {}
    ranks_np = np.asarray(ranks, dtype=np.float64)
    for k in ks:
        hit = (ranks_np <= k).astype(np.float64)
        out[f"HR@{k}"] = float(hit.mean())
        out[f"NDCG@{k}"] = float(np.where(ranks_np <= k, 1.0 / np.log2(ranks_np + 1.0), 0.0).mean())
        out[f"MRR@{k}"] = float(np.where(ranks_np <= k, 1.0 / ranks_np, 0.0).mean())
    return out


def compute_flow_loss(flow_pred: torch.Tensor, flow_target: torch.Tensor, loss_type: str = "mse_norm") -> torch.Tensor:
    if loss_type == "cosine":
        return (1.0 - F.cosine_similarity(flow_pred, flow_target, dim=-1)).mean()
    if loss_type == "mse_norm":
        return F.mse_loss(F.normalize(flow_pred, dim=-1), F.normalize(flow_target, dim=-1))
    return F.mse_loss(flow_pred, flow_target)


def make_bridge_state(
    model: RDSBRec,
    e0: torch.Tensor,
    e1: torch.Tensor,
    t: torch.Tensor,
    user_sem: Optional[torch.Tensor],
    bridge_type: str,
    scheduler_name: str,
    detach_flow_target: bool,
    midpoint_override: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if bridge_type == "semantic_midpoint":
        if midpoint_override is not None:
            m = midpoint_override
        else:
            if user_sem is None:
                raise ValueError("semantic_midpoint requires user_sem_emb.npy")
            m = model.semantic_midpoint(user_sem)
        e0_z = e0.detach() if detach_flow_target else e0
        e1_z = e1.detach() if detach_flow_target else e1
        m_z = m
        e0_t = e0.detach() if detach_flow_target else e0
        e1_t = e1.detach() if detach_flow_target else e1
        m_t = m.detach() if detach_flow_target else m
        s = t.view(-1, 1)  # use linear time for the piecewise midpoint bridge
        first = (s < 0.5).float()
        z_first = (1.0 - 2.0 * s) * e0_z + (2.0 * s) * m_z
        z_second = (2.0 - 2.0 * s) * m_z + (2.0 * s - 1.0) * e1_z
        zt_mid = first * z_first + (1.0 - first) * z_second
        v_first = 2.0 * (m_t - e0_t)
        v_second = 2.0 * (e1_t - m_t)
        flow_mid = first * v_first + (1.0 - first) * v_second
        zt = zt_mid
        flow_target = flow_mid
        return zt, flow_target

    kt = kappa_tensor(t, scheduler_name).view(-1, 1)
    e0_b = e0.detach() if detach_flow_target else e0
    e1_b = e1.detach() if detach_flow_target else e1
    zt = (1.0 - kt) * e0_b + kt * e1_b
    flow_target = e1_b - e0_b
    return zt, flow_target


def integrate_to_one(
    model: RDSBRec,
    seq: torch.Tensor,
    zt: torch.Tensor,
    t: torch.Tensor,
    user_sem: Optional[torch.Tensor],
    steps: int,
) -> torch.Tensor:
    steps = max(1, int(steps))
    z = zt
    for k in range(steps):
        tk = t + (1.0 - t) * (float(k) / float(steps))
        dt = ((1.0 - t) / float(steps)).view(-1, 1)
        h = model.bridge_hidden(seq, xt=None, t=tk, xt_emb=z, user_sem_emb=user_sem)
        v = model.flow_head(h)
        z = z + dt * v
    return z


def recent_semantic_from_seq(seq: torch.Tensor, item_sem_tensor: torch.Tensor, gamma: float) -> torch.Tensor:
    """Compute recent-aware user semantic vector from current padded item sequence."""
    # Final improvement 1 implementation: instead of using one fixed user_sem_emb
    # built from the whole history, this builds r_u^recent from the current prefix.
    # More recent items receive larger exp(-gamma * distance_to_now) weights.
    item_sem = item_sem_tensor[seq.clamp(min=0, max=item_sem_tensor.size(0) - 1)]
    mask = seq.gt(0).float()
    seq_len = seq.size(1)
    pos = torch.arange(seq_len, device=seq.device).float().view(1, seq_len)
    dist_to_end = (seq_len - 1) - pos
    weights = torch.exp(-float(gamma) * dist_to_end) * mask
    denom = weights.sum(dim=1, keepdim=True).clamp(min=1e-12)
    sem = (item_sem * weights.unsqueeze(-1)).sum(dim=1) / denom
    return F.normalize(sem, dim=-1)



def train_one_epoch(
    model,
    loader,
    optimizer,
    device,
    args,
    user_sem_tensor: Optional[torch.Tensor],
    random_midpoint_tensor: Optional[torch.Tensor] = None,
    random_midpoint_items: Optional[torch.Tensor] = None,
    item_sem_tensor: Optional[torch.Tensor] = None,
):
    model.train()
    total_loss = total_gen = total_flow = total_seq = 0.0
    n = 0
    pbar = tqdm(loader, desc="train", leave=False)
    for batch in pbar:
        users = batch["user"].to(device)
        seq = batch["seq"].to(device)
        t = batch["t"].to(device)
        target = batch["target"].to(device)
        source = batch["source"].to(device)
        # Final improvement 1 hook: when enabled, both semantic midpoint and
        # semantic condition use the current prefix's recent-aware semantic vector.
        if getattr(args, "recent_sem_midpoint", False) and item_sem_tensor is not None:
            user_sem = recent_semantic_from_seq(seq, item_sem_tensor, args.recent_sem_gamma)
        else:
            user_sem = user_sem_tensor[users] if user_sem_tensor is not None else None

        optimizer.zero_grad(set_to_none=True)
        if getattr(args, "sequence_only", False):
            logits = model.sequence_logits(seq)
            loss_gen = F.cross_entropy(logits, target)
            loss_flow = torch.tensor(0.0, device=device)
            loss_seq = torch.tensor(0.0, device=device)
            loss = loss_gen
        else:
            e0 = model.item_emb(source)
            e1 = model.item_emb(target)
            midpoint_override = None
            if args.bridge_type == "semantic_midpoint":
                midpoint_mode = getattr(args, "midpoint_mode", "semantic")
                if midpoint_mode == "random_vector" and random_midpoint_tensor is not None:
                    midpoint_override = random_midpoint_tensor[users]
                elif midpoint_mode == "random_item" and random_midpoint_items is not None:
                    midpoint_override = model.item_emb(random_midpoint_items[users])
                elif midpoint_mode == "history_mean":
                    hist_mask = seq.gt(0).float().unsqueeze(-1)
                    hist_emb = model.item_emb(seq) * hist_mask
                    hist_len = hist_mask.sum(dim=1).clamp(min=1.0)
                    midpoint_override = hist_emb.sum(dim=1) / hist_len
            zt, flow_target = make_bridge_state(
                model=model,
                e0=e0,
                e1=e1,
                t=t,
                user_sem=user_sem,
                bridge_type=args.bridge_type,
                scheduler_name=args.scheduler,
                detach_flow_target=not args.no_detach_flow_target,
                midpoint_override=midpoint_override,
            )

            h = model.bridge_hidden(seq, xt=None, t=t, xt_emb=zt, user_sem_emb=user_sem)
            flow_pred = model.flow_head(h)

            if args.bridge_type == "straight" and int(args.train_flow_steps) == 1:
                kt = kappa_tensor(t, args.scheduler).view(-1, 1)
                z1_hat = zt + (1.0 - kt) * flow_pred
            else:
                z1_hat = integrate_to_one(model, seq, zt, t, user_sem, args.train_flow_steps)

            item_weight = model.item_emb.weight[: model.num_items + 1]
            flow_logits = z1_hat @ item_weight.t()
            flow_logits[:, 0] = -1e9
            logits = flow_logits
            loss_gen = F.cross_entropy(logits, target)
            loss_flow = compute_flow_loss(flow_pred, flow_target, args.flow_loss_type) if args.lambda_flow > 0 else torch.tensor(0.0, device=device)
            # Final improvement 2 hook: keep flow endpoint CE as the main loss,
            # then add a direct sequence CE term from the Transformer encoder.
            if getattr(args, "aux_seq_loss", False) and float(getattr(args, "lambda_seq", 0.0)) > 0:
                seq_aux_logits = model.sequence_logits(seq)
                loss_seq = F.cross_entropy(seq_aux_logits, target)
            else:
                loss_seq = torch.tensor(0.0, device=device)
            loss = loss_gen + args.lambda_flow * loss_flow + float(getattr(args, "lambda_seq", 0.0)) * loss_seq
        loss.backward()
        if args.grad_clip and args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        bs = seq.size(0)
        total_loss += loss.item() * bs
        total_gen += loss_gen.item() * bs
        total_flow += loss_flow.item() * bs
        total_seq += loss_seq.item() * bs
        n += bs
        pbar.set_postfix(loss=total_loss / n, gen=total_gen / n, flow=total_flow / n, seq=total_seq / n)
    return {"loss": total_loss / n, "gen_rec_loss": total_gen / n, "flow_loss": total_flow / n, "seq_loss": total_seq / n}


@torch.no_grad()
def evaluate(model, loader, source_prior_topm, device, args, user_sem_tensor: Optional[torch.Tensor], item_sem_tensor: Optional[torch.Tensor] = None):
    model.eval()
    ranks = []
    target_in_source = 0
    total_eval = 0
    for batch in tqdm(loader, desc="eval", leave=False):
        users_cpu = batch["user"].numpy()
        users = batch["user"].to(device)
        seq = batch["seq"].to(device)
        target = batch["target"].to(device)
        target_np = target.cpu().numpy().astype(np.int64)
        if getattr(args, "sequence_only", False):
            total_eval += int(target.size(0))
            logits = model.sequence_logits(seq)
        else:
            src_rows = []
            for u, tgt in zip(users_cpu, target_np):
                prior = source_prior_topm[int(u)] if int(u) < len(source_prior_topm) else []
                prior_list = [int(s) for s in prior if 1 <= int(s) <= model.num_items]
                if int(tgt) in set(prior_list[: args.eval_num_sources]):
                    target_in_source += 1
                candidates = [s for s in prior_list if s != int(tgt)]
                total_eval += 1
                if len(candidates) == 0:
                    candidates = [model.mask_id] * args.eval_num_sources
                src_rows.append(np.asarray(candidates, dtype=np.int64))
            final_rows = []
            for candidates in src_rows:
                candidates = list(candidates)
                candidates = candidates[: args.eval_num_sources]
                if len(candidates) < args.eval_num_sources:
                    candidates += [candidates[-1]] * (args.eval_num_sources - len(candidates))
                final_rows.append(np.asarray(candidates, dtype=np.int64))
            source_items = torch.tensor(np.stack(final_rows), dtype=torch.long, device=device)
            # Final improvement 1 is also applied during evaluation so the
            # train/eval semantic midpoint definition stays consistent.
            if getattr(args, "recent_sem_midpoint", False) and item_sem_tensor is not None:
                user_sem = recent_semantic_from_seq(seq, item_sem_tensor, args.recent_sem_gamma)
            else:
                user_sem = user_sem_tensor[users] if user_sem_tensor is not None else None
            flow_logits = model.recommend_logits(
                seq=seq,
                source_items=source_items,
                user_sem_emb=user_sem,
                infer_mode=args.infer_mode,
                flow_steps=args.flow_steps,
                hybrid_alpha=args.hybrid_alpha,
                source_agg=args.source_agg,
            )
            logits = flow_logits
        logits[:, 0] = -1e9
        if not args.no_mask_history:
            for row, seen_items in enumerate(batch["seen"]):
                seen_items = seen_items.to(device)
                seen_items = seen_items[seen_items != target[row]]
                seen_items = seen_items[(seen_items >= 1) & (seen_items < logits.size(1))]
                logits[row, seen_items] = -1e9
        target_scores = logits.gather(1, target.view(-1, 1)).squeeze(1)
        rank = (logits > target_scores.view(-1, 1)).sum(dim=1) + 1
        ranks.extend(rank.cpu().tolist())
    metrics = compute_metrics_from_ranks(ranks, args.ks)
    if not getattr(args, "sequence_only", False):
        metrics[f"TargetInSource@{args.eval_num_sources}"] = float(target_in_source / max(total_eval, 1))
    return metrics


def run_training(args):
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)
    bundle = load_data(args)
    data = bundle.processed
    num_items = int(data["num_items"])
    num_users = int(data["num_users"])

    midpoint_mode = getattr(args, "midpoint_mode", "semantic")
    # Final improvement 1 flag: decides whether semantic bridge conditioning uses
    # current-prefix recent semantics or the precomputed global user_sem_emb.
    use_recent_sem = bool(getattr(args, "recent_sem_midpoint", False))
    if getattr(args, "sequence_only", False):
        use_sem_condition = False
        need_user_sem = False
    else:
        use_sem_condition = (args.use_llm_condition or args.bridge_type == "semantic_midpoint") and not getattr(args, "no_semantic_condition", False)
        need_user_sem = use_sem_condition or (args.bridge_type == "semantic_midpoint" and midpoint_mode == "semantic")
        if need_user_sem and use_recent_sem and bundle.item_sem_emb is None:
            raise FileNotFoundError("--recent_sem_midpoint requires item_sem_emb.npy. Run build_llm_bridge_features.py first.")
        if need_user_sem and not use_recent_sem and bundle.user_sem_emb is None:
            raise FileNotFoundError("This setting requires user_sem_emb.npy. Run build_llm_bridge_features.py first.")
    sem_dim = 0
    if need_user_sem:
        if use_recent_sem and bundle.item_sem_emb is not None:
            sem_dim = int(bundle.item_sem_emb.shape[1])
        elif bundle.user_sem_emb is not None:
            sem_dim = int(bundle.user_sem_emb.shape[1])
    user_sem_tensor = None
    item_sem_tensor = None
    # Final improvement 1 needs item-level semantic vectors at runtime because
    # r_u^recent is computed online from the current prefix item ids.
    if bundle.item_sem_emb is not None and (use_recent_sem and need_user_sem):
        item_sem = bundle.item_sem_emb
        if item_sem.shape[0] <= num_items:
            pad = np.zeros((num_items + 1 - item_sem.shape[0], item_sem.shape[1]), dtype=np.float32)
            item_sem = np.concatenate([item_sem, pad], axis=0)
        item_sem_tensor = torch.tensor(item_sem, dtype=torch.float32, device=device)
    if bundle.user_sem_emb is not None and need_user_sem and not use_recent_sem:
        user_sem = bundle.user_sem_emb
        if user_sem.shape[0] <= num_users:
            pad = np.zeros((num_users + 1 - user_sem.shape[0], user_sem.shape[1]), dtype=np.float32)
            user_sem = np.concatenate([user_sem, pad], axis=0)
        user_sem_tensor = torch.tensor(user_sem, dtype=torch.float32, device=device)

    train_ds = BridgeTrainDataset(
        train_seq=data["train_seq"],
        source_prior_topm=bundle.source_prior_topm,
        num_items=num_items,
        max_seq_len=args.max_seq_len,
        min_prefix_len=args.min_prefix_len,
        max_samples_per_user=args.max_samples_per_user,
        seed=args.seed,
        source_policy=args.source_policy,
        item_sem_emb=bundle.item_sem_emb,
        user_sem_emb=bundle.user_sem_emb,
        source_candidate_m=args.source_candidate_m,
        sb_ref_epsilon=args.sb_ref_epsilon,
        sb_user_gamma=args.sb_user_gamma,
    )
    val_ds = EvalDataset(data["train_seq"], data["val_item"], data["test_item"], "val", args.max_seq_len)
    test_ds = EvalDataset(data["train_seq"], data["val_item"], data["test_item"], "test", args.max_seq_len)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True, collate_fn=eval_collate)
    test_loader = DataLoader(test_ds, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True, collate_fn=eval_collate)

    model = RDSBRec(
        num_items=num_items,
        hidden_dim=args.hidden_dim,
        max_seq_len=args.max_seq_len,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        dropout=args.dropout,
        tie_output=not args.no_tie_output,
        use_flow_head=not getattr(args, "sequence_only", False),
        sem_dim=sem_dim,
        use_semantic_condition=use_sem_condition,
        use_semantic_midpoint=(args.bridge_type == "semantic_midpoint" and midpoint_mode == "semantic" and not getattr(args, "sequence_only", False)),
    ).to(device)

    random_midpoint_tensor = None
    random_midpoint_items = None
    if not getattr(args, "sequence_only", False) and args.bridge_type == "semantic_midpoint":
        if midpoint_mode == "random_vector":
            gen = torch.Generator(device="cpu")
            gen.manual_seed(int(args.seed) + 20260)
            random_midpoint_tensor = torch.randn(num_users + 1, args.hidden_dim, generator=gen, dtype=torch.float32)
            random_midpoint_tensor = F.layer_norm(random_midpoint_tensor, (args.hidden_dim,)).to(device)
        elif midpoint_mode == "random_item":
            rng = np.random.default_rng(int(args.seed) + 20261)
            midpoint_item_ids = rng.integers(1, num_items + 1, size=(num_users + 1,), dtype=np.int64)
            midpoint_item_ids[0] = 0
            random_midpoint_items = torch.tensor(midpoint_item_ids, dtype=torch.long, device=device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1), eta_min=args.lr * 0.05)
    best_metric = -1.0
    best_epoch = 0
    bad_count = 0
    best_path = os.path.join(args.output_dir, "best_model.pt")
    log_path = os.path.join(args.output_dir, "train_log.jsonl")
    with open(os.path.join(args.output_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)

    print(f"Device={device}, users={num_users}, items={num_items}, train_samples={len(train_ds)}")
    if getattr(args, "sequence_only", False):
        print("Ablation=SequenceOnly | Transformer sequence encoder + next-item CE only")
    else:
        print(f"BridgeType={args.bridge_type}, MidpointMode={midpoint_mode}, SourcePolicy={args.source_policy}, sem_dim={sem_dim}, use_sem_condition={use_sem_condition}, recent_sem_midpoint={use_recent_sem}, recent_sem_gamma={getattr(args, 'recent_sem_gamma', 0.1)}, aux_seq_loss={getattr(args, 'aux_seq_loss', False)}, lambda_seq={getattr(args, 'lambda_seq', 0.1)}")

    for epoch in range(1, args.epochs + 1):
        train_stats = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            args,
            user_sem_tensor,
            random_midpoint_tensor=random_midpoint_tensor,
            random_midpoint_items=random_midpoint_items,
            item_sem_tensor=item_sem_tensor,
        )
        lr_scheduler.step()
        val_metrics = evaluate(model, val_loader, bundle.source_prior_topm, device, args, user_sem_tensor, item_sem_tensor=item_sem_tensor)
        current = val_metrics.get(args.main_metric, val_metrics.get("NDCG@10", 0.0))
        row = {"epoch": epoch, **train_stats, **{f"Val_{k}": v for k, v in val_metrics.items()}}
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        metric_str = " ".join([f"{m}={v:.4f}" for m, v in val_metrics.items() if m in ["HR@10", "NDCG@10", "MRR@10", "HR@20", "NDCG@20"]])
        print(f"Epoch {epoch:03d} | Loss={train_stats['loss']:.4f} GenRec={train_stats['gen_rec_loss']:.4f} Flow={train_stats['flow_loss']:.4f} Seq={train_stats.get('seq_loss', 0.0):.4f} | {metric_str}")
        if current > best_metric:
            best_metric = current
            best_epoch = epoch
            bad_count = 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "best_metric": best_metric, "args": vars(args)}, best_path)
        else:
            bad_count += 1
            if bad_count >= args.patience:
                print(f"Early stopping at epoch {epoch}. Best epoch={best_epoch}, {args.main_metric}={best_metric:.6f}")
                break

    print("Loading best model and evaluating test set...")
    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    test_metrics = evaluate(model, test_loader, bundle.source_prior_topm, device, args, user_sem_tensor, item_sem_tensor=item_sem_tensor)
    print("[Test Metrics] BestEpoch={} | {}".format(best_epoch, " ".join([f"{k}={v:.4f}" for k, v in test_metrics.items()])))
    with open(os.path.join(args.output_dir, "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"best_epoch": best_epoch, "best_val": best_metric, "test": test_metrics}, f, indent=2)
    return test_metrics
