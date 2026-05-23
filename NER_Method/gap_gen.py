# NER_Method_no_gap/gap_gen.py
import argparse
import json
import math
import os
from typing import Dict, List

import numpy as np


def _load_is_augmented_map(train_file: str, id_column: str) -> Dict[str, bool]:
    out: Dict[str, bool] = {}
    with open(train_file, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                raise ValueError(f"Empty line at {lineno}")
            try:
                r = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSONL at line {lineno}: {e}") from e
            if not isinstance(r, dict):
                raise ValueError(f"JSONL line {lineno} must be an object.")
            if id_column not in r:
                raise KeyError(f"Missing '{id_column}' at line {lineno}.")
            out[str(r[id_column])] = bool(r.get("is_augmented", False))
    return out


def _compute_distributions_count(y_count: np.ndarray, slice_id: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if y_count.ndim != 2:
        raise ValueError(f"y_count must be (N,K), got {y_count.shape}")
    if slice_id.ndim != 1:
        raise ValueError(f"slice_id must be (N,), got {slice_id.shape}")
    if y_count.shape[0] != slice_id.shape[0]:
        raise ValueError("y_count and slice_id length mismatch")

    n = int(y_count.shape[0])
    p_global = (y_count.sum(axis=0) / float(n)).astype(np.float64)

    num_slices = int(slice_id.max()) + 1
    K = int(y_count.shape[1])
    p_local = np.zeros((num_slices, K), dtype=np.float64)
    for s in range(num_slices):
        idx = np.where(slice_id == s)[0]
        if idx.size == 0:
            continue
        p_local[s] = (y_count[idx].sum(axis=0) / float(idx.size))
    return p_global, p_local


def _type_scores_from_p(p: np.ndarray, K: int) -> np.ndarray:
    if p.ndim != 2:
        raise ValueError(f"p must be (N,D), got {p.shape}")
    if p.shape[1] != 3 * K:
        raise ValueError(f"p dim mismatch: expected D=3*K={3*K}, got D={p.shape[1]}")
    if not np.isfinite(p).all():
        raise ValueError("p contains NaN/Inf")

    x = p.reshape(p.shape[0], K, 3).astype(np.float64)
    return x.mean(axis=2)  # (N,K)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_file", type=str, required=True, help="Path to training JSONL (one object per line).")
    parser.add_argument("--id_column", type=str, default="id")
    parser.add_argument(
        "--export_dir",
        type=str,
        required=True,
        help="Directory that stores ids.npy/y.npy/p.npy (+schemas).",
    )
    parser.add_argument("--slicing_dir", type=str, required=True, help="Directory that stores slice_id.npy.")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--threshold", type=float, default=0.1)
    parser.add_argument("--max_augment", type=int, default=50)
    parser.add_argument("--move_frac", type=float, default=0.2)
    parser.add_argument("--size_exp", type=float, default=0.5)
    parser.add_argument("--min_slice_size", type=int, default=0)
    parser.add_argument(
        "--per_uid_want",
        type=int,
        default=1,
        help="Each selected seed uid will be assigned this augmentation count in augmentation_plan.json.",
    )
    args = parser.parse_args()

    if args.per_uid_want <= 0:
        raise ValueError("--per_uid_want must be > 0")

    ids = np.load(os.path.join(args.export_dir, "ids.npy"), allow_pickle=True)
    y = np.load(os.path.join(args.export_dir, "y.npy"), allow_pickle=True)
    p = np.load(os.path.join(args.export_dir, "p.npy"))
    slice_id = np.load(os.path.join(args.slicing_dir, "slice_id.npy")).astype(int)

    if ids.ndim != 1:
        raise ValueError(f"ids.npy must be 1-D, got {ids.shape}")
    if y.ndim != 2:
        raise ValueError(f"y.npy must be 2-D (N,K) counts, got {y.shape}")
    if not np.issubdtype(y.dtype, np.integer):
        raise ValueError(f"y.npy must be integer counts, got dtype={y.dtype}")
    if (y < 0).any():
        raise ValueError("y.npy contains negative counts")
    if not (len(ids) == y.shape[0] == p.shape[0] == slice_id.shape[0]):
        raise ValueError("ids/y/p/slice_id lengths must match")

    K = int(y.shape[1])
    type_score = _type_scores_from_p(p, K)  # (N,K)

    is_aug_map = _load_is_augmented_map(args.train_file, args.id_column)
    aligned_ids = [str(x) for x in ids.tolist()]
    missing = [uid for uid in aligned_ids if uid not in is_aug_map]
    if missing:
        raise ValueError(f"{len(missing)} export ids not found in train_file. Example: {missing[:5]}")
    aug_mask = np.array([bool(is_aug_map[uid]) for uid in aligned_ids], dtype=bool)

    p_global, p_local = _compute_distributions_count(y.astype(np.int64), slice_id)

    augmentation_plan: Dict[str, int] = {}
    slice_stats: Dict[int, Dict[str, float]] = {}

    print("Slice augmentation counts:")
    for s in range(p_local.shape[0]):
        idx_all = np.where(slice_id == s)[0]
        if idx_all.size == 0:
            print(f"[SLICE-SKIP] s={s} reason=empty")
            continue
        if idx_all.size < args.min_slice_size:
            print(f"[SLICE-SKIP] s={s} reason=min_slice_size size={int(idx_all.size)} min={args.min_slice_size}")
            continue

        gap_total = float(np.sum(np.abs(p_global - p_local[s])))
        if gap_total <= args.threshold:
            print(f"[SLICE-SKIP] s={s} reason=gap_below_threshold gap={gap_total:.6f} thr={args.threshold}")
            continue

        deficit = np.maximum(0.0, p_global - p_local[s])
        deficit_mass = float(deficit.sum())
        if deficit_mass <= 0:
            print(f"[SLICE-SKIP] s={s} reason=deficit_mass_zero")
            continue

        # Only sample from non-augmented examples
        idx = idx_all[~aug_mask[idx_all]]
        if idx.size == 0:
            print(f"[SLICE-SKIP] s={s} reason=no_non_aug_candidates")
            continue

        effective_size = float(idx.size) ** float(args.size_exp)
        num_to_augment = math.ceil(effective_size * deficit_mass * args.move_frac)
        num_to_augment = min(num_to_augment, args.max_augment, int(idx.size))
        if num_to_augment <= 0:
            print(f"[SLICE-SKIP] s={s} reason=num_to_augment_zero")
            continue

        # Allocate quotas across deficit types
        deficit_labels = np.where(deficit > 0)[0]
        weights = deficit / deficit_mass
        raw = num_to_augment * weights
        base = np.floor(raw).astype(int)
        remain = num_to_augment - int(base.sum())
        if remain > 0:
            fractional = raw - base
            order = np.argsort(fractional)[::-1]
            for k in order:
                if remain <= 0:
                    break
                if deficit[k] <= 0:
                    continue
                base[k] += 1
                remain -= 1
        quotas = base.astype(int)

        selected: List[int] = []
        selected_set = set()

        def _add_candidates_for_label(candidates: np.ndarray, label_k: int, quota: int) -> None:
            if quota <= 0 or candidates.size == 0:
                return
            scores = type_score[candidates, label_k]
            order = np.argsort(-scores)
            added = 0
            for pos in order:
                if added >= quota or len(selected) >= num_to_augment:
                    break
                si = int(candidates[pos])
                if si in selected_set:
                    continue
                selected.append(si)
                selected_set.add(si)
                added += 1

        # Stage A: per-type selection (only choose examples where y_count>0 for that type)
        label_order = np.where(quotas > 0)[0]
        label_order = label_order[np.argsort(-quotas[label_order])]
        for k in label_order:
            cand = idx[y[idx, k] > 0]
            _add_candidates_for_label(cand, int(k), int(quotas[k]))
            if len(selected) >= num_to_augment:
                break

        # Stage B: fill remaining with any deficit-type-present examples (max type_score over deficit types)
        if len(selected) < num_to_augment and deficit_labels.size > 0:
            present = (y[idx][:, deficit_labels] > 0)
            if present.any():
                scores = type_score[idx][:, deficit_labels]
                masked = np.where(present, scores, -1e18)
                agg = masked.max(axis=1)  # (idx.size,)
                ok = agg > -1e17
                cand2 = idx[ok]
                agg2 = agg[ok]
                order = np.argsort(-agg2)
                need = num_to_augment - len(selected)
                added = 0
                for pos in order:
                    if added >= need or len(selected) >= num_to_augment:
                        break
                    si = int(cand2[pos])
                    if si in selected_set:
                        continue
                    selected.append(si)
                    selected_set.add(si)
                    added += 1

        if not selected:
            print(f"[SLICE-SKIP] s={s} reason=selected_empty")
            continue

        print(f"{s}: {len(selected)}")
        for si in selected:
            augmentation_plan[str(ids[si])] = int(args.per_uid_want)

        slice_stats[s] = {
            "gap_l1": gap_total,
            "deficit_mass": deficit_mass,
            "slice_size_all": int(idx_all.size),
            "slice_size_candidates": int(idx.size),
            "num_selected": int(len(selected)),
        }

    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "augmentation_plan.json"), "w") as f:
        json.dump({k: int(v) for k, v in augmentation_plan.items()}, f, indent=2)
    with open(os.path.join(args.output_dir, "augmentation_stats.json"), "w") as f:
        json.dump(slice_stats, f, indent=2)


if __name__ == "__main__":
    main()
