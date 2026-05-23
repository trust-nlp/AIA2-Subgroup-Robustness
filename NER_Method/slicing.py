# NER_Method/slicing.py
import argparse
import json
import os
from typing import Dict, List, Sequence

import igraph as ig
import leidenalg
import numpy as np
import torch
from sklearn.neighbors import kneighbors_graph
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


def row_l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.maximum(norms, eps)
    return x / norms


def _load_id_text_map(train_file: str, id_column: str, text_column: str) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    with open(train_file, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                raise ValueError(f"Empty line at {lineno}")
            try:
                item = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSONL at line {lineno}: {e}") from e

            if not isinstance(item, dict):
                raise ValueError(f"JSONL line {lineno} must be an object.")
            if id_column not in item:
                raise KeyError(f"Missing '{id_column}' at line {lineno}.")
            if text_column not in item:
                raise KeyError(f"Missing '{text_column}' at line {lineno}.")

            val = item[text_column]
            if isinstance(val, list):
                if not all(isinstance(x, str) for x in val):
                    raise ValueError(f"{text_column} must be List[str] at line {lineno}.")
                val = " ".join(val)
            elif not isinstance(val, str):
                raise ValueError(f"{text_column} must be str or List[str] at line {lineno}.")

            uid = str(item[id_column])
            if uid in mapping:
                raise ValueError(f"Duplicate id '{uid}' at line {lineno}")
            mapping[uid] = val

    return mapping


def _batch(iterable: Sequence[str], size: int) -> Sequence[Sequence[str]]:
    for i in range(0, len(iterable), size):
        yield iterable[i : i + size]


def get_bge_embeddings(
    text_list: List[str],
    model_path: str,
    batch_size: int,
    device: str,
) -> np.ndarray:
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModel.from_pretrained(model_path).to(device)
    model.eval()

    embeddings = []
    for batch in tqdm(_batch(text_list, batch_size), desc="Encoding with BGE"):
        enc = tokenizer(
            list(batch),
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            outputs = model(**enc)
            pooled = outputs[0][:, 0]
        pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
        embeddings.append(pooled.cpu().numpy())
    return np.concatenate(embeddings, axis=0)


def build_knn_graph(u: np.ndarray, n_neighbors: int) -> ig.Graph:
    num_samples = u.shape[0]
    if num_samples < 2:
        raise ValueError(f"Need at least 2 samples to build KNN graph, got {num_samples}.")

    k = min(n_neighbors, max(1, num_samples - 1))
    knn = kneighbors_graph(u, n_neighbors=k, mode="connectivity", include_self=False)
    sources, targets = knn.nonzero()
    sources = sources.astype(np.int64)
    targets = targets.astype(np.int64)
    self_edges = sources == targets
    if np.any(self_edges):
        raise RuntimeError(f"Unexpected self-edges in KNN graph: {int(self_edges.sum())}")
    edges = set()
    for s, t in zip(sources.tolist(), targets.tolist()):
        a, b = sorted((int(s), int(t)))
        edges.add((a, b))
    g = ig.Graph()
    g.add_vertices(num_samples)
    if edges:
        g.add_edges(list(edges))
    return g


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_file", type=str, required=True, help="Path to training JSONL.")
    parser.add_argument(
        "--export_dir",
        type=str,
        required=True,
        help="Directory containing export artifacts (ids.npy + p.npy).",
    )
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--embedding_model_path", type=str, required=True)
    parser.add_argument("--text_column", type=str, default="text")
    parser.add_argument("--id_column", type=str, default="id")
    parser.add_argument("--embedding_cache", type=str, default=None, help="Optional pre-computed embedding path.")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--device", type=str, default=None, help="Device for embedding model.")
    parser.add_argument("--n_neighbors", type=int, default=15)
    parser.add_argument("--resolution", type=float, default=1.0)
    parser.add_argument("--alpha", type=float, default=0.1)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    device = args.device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    ids_path = os.path.join(args.export_dir, "ids.npy")
    if not os.path.exists(ids_path):
        raise FileNotFoundError(
            f"ids.npy not found under {args.export_dir}. Please rerun NER training with --export_predictions."
        )
    aligned_ids = np.load(ids_path, allow_pickle=True)
    aligned_ids_str = [str(x) for x in aligned_ids.tolist()]

    cache_path = args.embedding_cache
    if cache_path is None:
        cache_path = os.path.join(args.output_dir, "bge_embeddings.npy")
    cache_ids_path = f"{cache_path}.ids.npy"

    use_cache = False
    if os.path.exists(cache_path) and os.path.exists(cache_ids_path):
        cached_ids = np.load(cache_ids_path, allow_pickle=True)
        if cached_ids.shape == aligned_ids.shape and np.array_equal(cached_ids, aligned_ids):
            print(f"Loading cached embeddings from {cache_path}")
            z_bge = np.load(cache_path)
            use_cache = True
            # Keep/refresh ids sidecar to guarantee alignment.
            np.save(cache_ids_path, aligned_ids)
        else:
            raise ValueError(
                "Cached embeddings IDs mismatch export ids.npy; delete cache and rerun slicing."
            )

    if not use_cache:
        id_to_text = _load_id_text_map(args.train_file, args.id_column, args.text_column)
        missing = [uid for uid in aligned_ids_str if uid not in id_to_text]
        if missing:
            raise ValueError(f"{len(missing)} IDs from ids.npy were not found in training data. Example: {missing[:5]}")
        texts = [id_to_text[uid] for uid in aligned_ids_str]
        z_bge = get_bge_embeddings(texts, args.embedding_model_path, args.batch_size, device)
        np.save(cache_path, z_bge)
        np.save(cache_ids_path, aligned_ids)
    if z_bge.shape[0] != len(aligned_ids):
        raise ValueError(
            f"Embedding count ({z_bge.shape[0]}) does not match ids count ({len(aligned_ids)}). Recompute embeddings."
        )

    # ---- load p (boundary behavior vector) ----
    p_path = os.path.join(args.export_dir, "p.npy")
    if not os.path.exists(p_path):
        raise FileNotFoundError(
            f"p.npy not found under {args.export_dir}. "
            "Rerun NER training with --export_predictions to generate export/p.npy."
        )
    p = np.load(p_path).astype(np.float32)

    if p.shape[0] != len(aligned_ids):
        raise ValueError(
            f"p count ({p.shape[0]}) != ids count ({len(aligned_ids)}); export alignment broken."
        )

    z_norm = row_l2_normalize(z_bge.astype(np.float32))

    p_norm = row_l2_normalize(p.astype(np.float32))
    u = np.concatenate([z_norm, args.alpha * p_norm], axis=1)

    graph = build_knn_graph(u, args.n_neighbors)
    if graph.ecount() == 0:
        raise RuntimeError(
            "KNN graph has no edges. "
            "This usually means num_samples<2 or n_neighbors is invalid, or embeddings are degenerate."
        )
    partition = leidenalg.find_partition(
        graph,
        leidenalg.RBConfigurationVertexPartition,
        resolution_parameter=args.resolution,
        seed=42,
    )
    labels = np.array(partition.membership, dtype=np.int64)

    np.save(os.path.join(args.output_dir, "slice_id.npy"), labels)

    unique, counts = np.unique(labels, return_counts=True)
    summary = {
        "num_slices": int(unique.shape[0]),
        "resolution": float(args.resolution),
        "alpha": float(args.alpha),
        "n_neighbors": int(args.n_neighbors),
        "counts": {int(k): int(v) for k, v in zip(unique.tolist(), counts.tolist())},
    }
    with open(os.path.join(args.output_dir, "slicing_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
