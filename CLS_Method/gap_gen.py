# CLS_Method/gap_gen.py
import argparse
import json
import math
import os
from typing import Any, Dict, List, Tuple

import numpy as np


def _read_json_any(path: str) -> Any:
    with open(path, "r") as f:
        try:
            return json.load(f)
        except json.JSONDecodeError:
            f.seek(0)
            return [json.loads(line) for line in f if line.strip()]


def _load_is_augmented_map(train_file: str, id_column: str) -> Dict[str, bool]:
    raw = _read_json_any(train_file)
    if not isinstance(raw, list):
        raise ValueError("train_file must be a JSON list of objects.")
    out: Dict[str, bool] = {}
    for r in raw:
        if not isinstance(r, dict):
            raise ValueError("train_file must be a JSON list of objects.")
        if id_column not in r:
            raise KeyError(f"ID column '{id_column}' missing from training data.")
        out[str(r[id_column])] = bool(r.get("is_augmented", False))
    return out


def _encode_single_label(y: np.ndarray) -> np.ndarray:
    if np.issubdtype(y.dtype, np.integer):
        return y.astype(int)
    _, inv = np.unique(y, return_inverse=True)
    return inv.astype(int)


def _compute_distributions_single(y: np.ndarray, slice_id: np.ndarray, num_classes: int):
    n = y.shape[0]
    global_counts = np.bincount(y, minlength=num_classes).astype(np.float64)
    p_global = global_counts / float(n)

    num_slices = int(slice_id.max()) + 1
    slice_counts = np.zeros((num_slices, num_classes), dtype=np.float64)
    slice_sizes = np.zeros(num_slices, dtype=np.float64)
    for s in range(num_slices):
        idx = np.where(slice_id == s)[0]
        slice_sizes[s] = float(idx.size)
        if idx.size == 0:
            continue
        slice_counts[s] = np.bincount(y[idx], minlength=num_classes)
    with np.errstate(divide="ignore", invalid="ignore"):
        p_local = slice_counts / np.maximum(slice_sizes[:, None], 1.0)
    return p_global, p_local


def _compute_distributions_multi(y: np.ndarray, slice_id: np.ndarray):
    n = y.shape[0]
    p_global = (y.sum(axis=0) / float(n)).astype(np.float64)
    num_slices = int(slice_id.max()) + 1
    p_local = np.zeros((num_slices, y.shape[1]), dtype=np.float64)
    for s in range(num_slices):
        idx = np.where(slice_id == s)[0]
        if idx.size == 0:
            continue
        p_local[s] = (y[idx].sum(axis=0) / float(idx.size))
    return p_global, p_local


def _compute_per_sample_loss(logits: np.ndarray, y: np.ndarray, multi_label: bool) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim == 1:
        logits = logits[:, None]
    if logits.shape[0] != y.shape[0]:
        raise ValueError("Logits and targets must have matching first dimension.")

    if multi_label:
        if logits.shape != y.shape:
            raise ValueError("Multi-label logits and targets must share the same shape.")
        abs_logits = np.abs(logits)
        losses = np.maximum(logits, 0.0) - logits * y + np.log1p(np.exp(-abs_logits))
        return losses.mean(axis=1)

    num_classes = logits.shape[1]
    if y.ndim != 1:
        raise ValueError("Single-label targets must be 1-D indices.")
    if np.max(y) >= num_classes:
        raise ValueError("Label index exceeds logits dimension.")
    shifted = logits - logits.max(axis=1, keepdims=True)
    logsumexp = np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    log_probs = shifted - logsumexp
    indices = np.arange(y.shape[0])
    return -log_probs[indices, y]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_file", type=str, required=True)
    parser.add_argument("--id_column", type=str, default="id")
    parser.add_argument("--export_dir", type=str, required=True, help="Directory that stores y.npy/logits.npy/ids.npy.")
    parser.add_argument("--slicing_dir", type=str, required=True, help="Directory that stores slice_id.npy.")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--threshold", type=float, default=0.1)
    parser.add_argument("--max_augment", type=int, default=50)
    parser.add_argument("--move_frac", type=float, default=0.2)
    parser.add_argument("--size_exp", type=float, default=0.5)
    parser.add_argument("--min_slice_size", type=int, default=0)
    parser.add_argument("--aug_per_seed", type=int, default=2, help="Number of augmentations to generate per selected seed.")
    args = parser.parse_args()

    if args.aug_per_seed <= 0:
        raise ValueError("--aug_per_seed must be > 0")

    y = np.load(os.path.join(args.export_dir, "y.npy"), allow_pickle=True)
    slice_id = np.load(os.path.join(args.slicing_dir, "slice_id.npy")).astype(int)
    ids = np.load(os.path.join(args.export_dir, "ids.npy"), allow_pickle=True)
    logits = np.load(os.path.join(args.export_dir, "logits.npy"))

    if not (len(y) == len(slice_id) == len(ids) == len(logits)):
        raise ValueError("y, slice_id, ids, and logits lengths must match.")

    is_aug_map = _load_is_augmented_map(args.train_file, args.id_column)
    aligned_ids = [str(x) for x in ids.tolist()]
    missing = [uid for uid in aligned_ids if uid not in is_aug_map]
    if missing:
        raise ValueError(f"{len(missing)} export ids not found in train_file. Example: {missing[:5]}")
    aug_mask = np.array([bool(is_aug_map[uid]) for uid in aligned_ids], dtype=bool)

    if y.ndim == 1:
        y_int = _encode_single_label(y)
        num_classes = int(y_int.max()) + 1
        p_global, p_local = _compute_distributions_single(y_int, slice_id, num_classes)
        per_sample_loss = _compute_per_sample_loss(logits, y_int, multi_label=False)
    else:
        y_float = y.astype(np.float64)
        p_global, p_local = _compute_distributions_multi(y_float, slice_id)
        per_sample_loss = _compute_per_sample_loss(logits, y_float, multi_label=True)

    augmentation_plan: Dict[str, int] = {}
    slice_stats: Dict[int, Dict[str, float]] = {}

    print("Slice augmentation counts:")
    for s in range(p_local.shape[0]):
        idx_all = np.where(slice_id == s)[0]
        if idx_all.size == 0:
            print(f"[SLICE-SKIP] s={s} reason=empty")
            continue
        if idx_all.size < args.min_slice_size:
            print(
                f"[SLICE-SKIP] s={s} reason=min_slice_size size={int(idx_all.size)} min={args.min_slice_size}"
            )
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

        deficit_labels = np.where(deficit > 0)[0]
        quotas = np.zeros_like(deficit, dtype=int)
        if deficit_labels.size > 0:
            weights = deficit / deficit_mass
            raw = num_to_augment * weights
            base = np.floor(raw).astype(int)
            remain = num_to_augment - int(base.sum())
            if remain > 0:
                fractional = raw - base
                order = np.argsort(fractional)[::-1]
                for c in order:
                    if remain <= 0:
                        break
                    if deficit[c] <= 0:
                        continue
                    base[c] += 1
                    remain -= 1
            quotas = base.astype(int)

        selected: List[int] = []
        selected_set = set()

        def _add_candidates(candidates: np.ndarray, quota: int) -> None:
            if quota <= 0 or candidates.size == 0:
                return
            order = np.argsort(-per_sample_loss[candidates])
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

        label_order = np.where(quotas > 0)[0]
        label_order = label_order[np.argsort(-quotas[label_order])]
        for c in label_order:
            if y.ndim == 1:
                cand = idx[y_int[idx] == c]
            else:
                cand = idx[y_float[idx, c] > 0.5]
            _add_candidates(cand, int(quotas[c]))
            if len(selected) >= num_to_augment:
                break

        if len(selected) < num_to_augment and deficit_labels.size > 0:
            if y.ndim == 1:
                cand = idx[np.isin(y_int[idx], deficit_labels)]
            else:
                m = np.zeros(idx.size, dtype=bool)
                for c in deficit_labels:
                    m |= (y_float[idx, c] > 0.5)
                cand = idx[m]
            _add_candidates(cand, num_to_augment - len(selected))

        if not selected:
            print(f"[SLICE-SKIP] s={s} reason=selected_empty")
            continue

        print(f"{s}: {len(selected)}")
        for si in selected:
            augmentation_plan[str(ids[si])] = int(args.aug_per_seed)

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
