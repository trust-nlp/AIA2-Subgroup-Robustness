# NER_Method/augment.py
#!/usr/bin/env python3
import argparse
import json
import os
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import transformers
from transformers import (
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForTokenClassification,
    AutoTokenizer,
)

PROMPT_TEMPLATE = (
    "You are generating data augmentation for a token-level NER task.\n"
    "You will be given a tokenized sentence (tokens are already split).\n\n"
    "Reference examples (masked entities; <ENT:TYPE> tokens appear ONLY here; do NOT output them):\n"
    "{refs_block}\n\n"
    "Hard constraints (must satisfy all):\n"
    "- Output ONLY one line.\n"
    "- Output must be space-separated tokens (SINGLE spaces).\n"
    "- You MUST keep every placeholder token EXACTLY unchanged.\n"
    "- Each placeholder token must appear EXACTLY once in the output.\n"
    "- Placeholders must be standalone tokens: do NOT attach any punctuation/quotes to them (e.g., \"__ENT0__ ,\" not \"__ENT0__,\").\n"
    "- Entities MUST be represented ONLY by placeholders (no entity surface forms).\n"
    "- Rewrite the non-placeholder context substantially; avoid copying long consecutive spans from the seed.\n"
    "- Keep punctuation tokenization style (punctuation is its own token if shown).\n\n"
    "Placeholders (types only):\n"
    "{placeholders_block}\n\n"
    "Seed template tokens (with placeholders):\n"
    "{seed_tokens_block}\n\n"
    "Output tokens now (space-separated, one line):"
)

REF_TRUNC_TOKENS = 60
NGRAM_N = 5
NGRAM_OVERLAP_THR = 0.60


def _infer_llm_family(model_path: str) -> str:
    s = str(model_path).lower()
    if "qwen" in s:
        return "qwen"
    if "phi-4" in s or "phi4" in s or "microsoft/phi" in s:
        return "phi"
    return "qwen"


def _apply_chat_template_compat(
    tok: AutoTokenizer,
    messages: List[Dict[str, str]],
    add_generation_prompt: bool,
    llm_family: str,
    enable_thinking: bool,
) -> str:
    kwargs = dict(tokenize=False, add_generation_prompt=add_generation_prompt)

    if not hasattr(tok, "apply_chat_template"):
        raise RuntimeError(
            "Tokenizer has no apply_chat_template(). "
            f"(llm_family={llm_family}, tokenizer={getattr(tok, 'name_or_path', None)}, transformers={transformers.__version__}) "
            "Please upgrade transformers, or use a model/tokenizer that provides a chat template."
        )

    if llm_family == "qwen":
        try:
            return tok.apply_chat_template(messages, **kwargs, enable_thinking=bool(enable_thinking))
        except TypeError:
            return tok.apply_chat_template(messages, **kwargs)
        except Exception as e:
            raise RuntimeError(
                f"apply_chat_template failed for llm_family=qwen "
                f"(tokenizer={getattr(tok, 'name_or_path', None)}, transformers={transformers.__version__}): {e}"
            ) from e

    try:
        return tok.apply_chat_template(messages, **kwargs)
    except Exception as e:
        raise RuntimeError(
            f"apply_chat_template failed for llm_family={llm_family} "
            f"(tokenizer={getattr(tok, 'name_or_path', None)}, transformers={transformers.__version__}): {e}"
        ) from e


def _load_jsonl_records(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                raise ValueError(f"Empty line at {lineno}")
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSONL at line {lineno}: {e}") from e
            if not isinstance(obj, dict):
                raise ValueError(f"JSONL line {lineno} must be an object.")
            rows.append(obj)
    return rows


def _write_jsonl_records(path: str, rows: List[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for obj in rows:
            if not isinstance(obj, dict):
                raise ValueError("Internal error: _write_jsonl_records expects dict rows.")
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def _read_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _first_line_only(s: str) -> str:
    s = str(s)
    lines = s.splitlines()
    return (lines[0] if lines else s).strip()


def _normalize_ws(s: str) -> str:
    return " ".join(str(s).strip().split())


def _safe_split_tokens(line: str) -> List[str]:
    line = _normalize_ws(_first_line_only(line))
    if not line:
        return []
    return line.split(" ")


def _format_seed_tokens(tokens: List[str]) -> str:
    return " ".join(tokens)


def _tag_type(tag: str) -> str:
    if tag.startswith("B-") or tag.startswith("I-"):
        return tag[2:]
    return tag


def _extract_entity_spans(tokens: List[str], tags: List[str]) -> List[Tuple[int, int]]:
    spans: List[Tuple[int, int]] = []
    i = 0
    n = len(tags)
    while i < n:
        t = tags[i]
        if t == "O":
            i += 1
            continue

        start = i
        cur_type = _tag_type(t)

        i += 1
        while i < n:
            ti = tags[i]
            if ti == "O":
                break
            if ti.startswith("B-"):
                break
            if _tag_type(ti) != cur_type:
                break
            i += 1

        spans.append((start, i))
    return spans


def _make_placeholders(n: int) -> List[str]:
    return [f"__ENT{i}__" for i in range(n)]


def _check_no_placeholder_collision(seed_tokens: List[str], placeholders: List[str]) -> None:
    seed_set = set(seed_tokens)
    for p in placeholders:
        if p in seed_set:
            raise ValueError(f"Placeholder token collides with an existing seed token: {p}")


def _build_template_with_placeholders(
    seed_tokens: List[str],
    seed_tags: List[str],
) -> Tuple[List[str], List[Dict[str, Any]]]:
    spans = _extract_entity_spans(seed_tokens, seed_tags)
    placeholders = _make_placeholders(len(spans))
    _check_no_placeholder_collision(seed_tokens, placeholders)

    entities: List[Dict[str, Any]] = []
    for idx, (s, e) in enumerate(spans):
        ent_tokens = seed_tokens[s:e]
        ent_tags = seed_tags[s:e]
        ent_type = _tag_type(ent_tags[0])
        entities.append(
            {
                "placeholder": placeholders[idx],
                "start": s,
                "end": e,
                "type": ent_type,
                "tokens": ent_tokens,
                "tags": ent_tags,
            }
        )

    out: List[str] = []
    cur = 0
    for ent in entities:
        s, e = int(ent["start"]), int(ent["end"])
        if s < cur:
            raise ValueError("Overlapping spans detected; input tags are inconsistent.")
        out.extend(seed_tokens[cur:s])
        out.append(str(ent["placeholder"]))
        cur = e
    out.extend(seed_tokens[cur:])
    return out, entities


def _format_placeholders_block(entities: List[Dict[str, Any]]) -> str:
    if not entities:
        return "(none)"
    lines = []
    for ent in entities:
        lines.append(f"{ent['placeholder']} => {ent['type']}")
    return "\n".join(lines)

def _mask_entities_for_ref(tokens: List[str], tags: List[str], max_tokens: int) -> str:
    if len(tokens) != len(tags):
        raise ValueError(f"len(tokens) != len(tags): {len(tokens)} vs {len(tags)}")
    spans = _extract_entity_spans(tokens, tags)
    out: List[str] = []
    cur = 0
    for s, e in spans:
        out.extend(tokens[cur:s])
        t = _tag_type(tags[s])
        out.append(f"<ENT:{t}>")
        cur = e
    out.extend(tokens[cur:])
    if max_tokens > 0 and len(out) > max_tokens:
        out = out[:max_tokens]
    return " ".join(out)

def _ngram_overlap_ratio(
    seed_tokens: List[str],
    cand_tokens: List[str],
    placeholders: List[str],
    n: int,
) -> float:
    if n <= 0:
        raise ValueError("n must be > 0")
    ph = set(placeholders)
    s = [t for t in seed_tokens if t not in ph]
    c = [t for t in cand_tokens if t not in ph]
    if len(s) < n or len(c) < n:
        return 0.0
    s_ngrams = {tuple(s[i : i + n]) for i in range(0, len(s) - n + 1)}
    c_ngrams = [tuple(c[i : i + n]) for i in range(0, len(c) - n + 1)]
    if not c_ngrams:
        return 0.0
    hit = sum(1 for g in c_ngrams if g in s_ngrams)
    return float(hit) / float(len(c_ngrams))


def _find_subsequence(haystack: List[str], needle: List[str]) -> int:
    if not needle:
        return -1
    m = len(needle)
    for i in range(0, len(haystack) - m + 1):
        if haystack[i : i + m] == needle:
            return i
    return -1


def _validate_template_output_tokens(
    cand_tokens: List[str],
    placeholders: List[str],
    entities: List[Dict[str, Any]],
    max_out_tokens: int,
) -> Tuple[bool, str]:
    if len(cand_tokens) == 0:
        return False, "empty"

    if max_out_tokens > 0 and len(cand_tokens) > max_out_tokens:
        return False, f"too_long cand={len(cand_tokens)} max={max_out_tokens}"

    counts: Dict[str, int] = {p: 0 for p in placeholders}
    for tok in cand_tokens:
        if tok in counts:
            counts[tok] += 1

    for p in placeholders:
        if counts[p] == 0:
            return False, f"placeholder_missing {p}"
        if counts[p] != 1:
            return False, f"placeholder_count {p}={counts[p]}"

    if any(tok.startswith("<ENT:") for tok in cand_tokens):
        return False, "ref_marker_forbidden"

    # NEW: forbid entity surface forms in output tokens
    for ent in entities:
        surface = list(ent["tokens"])
        pos = _find_subsequence(cand_tokens, surface)
        if pos >= 0:
            return False, f"surface_leak {ent['placeholder']} at={pos}"

    return True, "ok"


def _expand_placeholders_to_ner(
    template_tokens: List[str],
    entities: List[Dict[str, Any]],
) -> Tuple[List[str], List[str]]:
    ph2ent = {str(e["placeholder"]): e for e in entities}

    out_tokens: List[str] = []
    out_tags: List[str] = []

    for tok in template_tokens:
        if tok in ph2ent:
            ent = ph2ent[tok]
            out_tokens.extend(list(ent["tokens"]))
            out_tags.extend(list(ent["tags"]))
        else:
            out_tokens.append(tok)
            out_tags.append("O")

    if len(out_tokens) != len(out_tags):
        raise ValueError("Internal error: len(out_tokens) != len(out_tags) after expansion.")
    return out_tokens, out_tags


@torch.inference_mode()
def _bge_encode_cls(
    model: AutoModel,
    tokenizer: AutoTokenizer,
    texts: List[str],
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    vecs: List[np.ndarray] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        out = model(**enc)
        cls = out.last_hidden_state[:, 0, :]
        cls = torch.nn.functional.normalize(cls, p=2, dim=1)
        vecs.append(cls.detach().cpu().numpy())
    return np.vstack(vecs)


def _tokens_to_text(tokens: List[str]) -> str:
    return " ".join(tokens)


def _row_l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n = np.maximum(n, eps)
    return x / n


def _primary_type_from_ycount(y_row: np.ndarray, types: List[str]) -> str:
    if y_row.ndim != 1:
        raise ValueError(f"y_row must be 1-D, got {y_row.shape}")
    if int(y_row.sum()) <= 0:
        return "NONE"
    idx = int(np.argmax(y_row))
    return str(types[idx])


def _encode_tokens_and_tags_first_subword(
    tokens: List[str],
    tags: List[str],
    tokenizer: AutoTokenizer,
    label2id: Dict[str, int],
) -> Tuple[Dict[str, torch.Tensor], List[int]]:
    if len(tokens) != len(tags):
        raise ValueError(f"len(tokens) != len(tags): {len(tokens)} vs {len(tags)}")

    enc = tokenizer(
        tokens,
        is_split_into_words=True,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    )

    word_ids = enc.word_ids(batch_index=0)
    if word_ids is None:
        raise RuntimeError("Tokenizer does not provide word_ids; use a fast tokenizer.")

    labels = [-100] * len(word_ids)
    word_to_token_pos = [-1] * len(tokens)

    prev = None
    for ti, wi in enumerate(word_ids):
        if wi is None:
            continue
        if wi != prev:
            tag = tags[wi]
            if tag not in label2id:
                raise KeyError(f"Tag '{tag}' not in ner model label2id.")
            labels[ti] = int(label2id[tag])
            word_to_token_pos[wi] = ti
        prev = wi

    if any(p < 0 for p in word_to_token_pos):
        raise RuntimeError("Failed to map some words to token positions; encoding alignment broken.")

    enc["labels"] = torch.tensor([labels], dtype=torch.long)
    return enc, word_to_token_pos


def _build_boundary_behavior_p_vector(
    probs: np.ndarray,  # (T,C)
    tokens_tags: List[str],  # word-level tags length=W
    word_to_token_pos: List[int],  # length=W -> token index
    types: List[str],
    label2id: Dict[str, int],
) -> np.ndarray:
    K = len(types)
    out = np.zeros((K, 3), dtype=np.float32)

    if "O" not in label2id:
        raise KeyError("NER label2id missing 'O'.")

    o_id = int(label2id["O"])

    for k, t in enumerate(types):
        b = f"B-{t}"
        i = f"I-{t}"
        if b not in label2id or i not in label2id:
            raise KeyError(f"NER label2id missing '{b}' or '{i}' for type='{t}'.")

        b_id = int(label2id[b])
        i_id = int(label2id[i])

        b_words = [w for w, tg in enumerate(tokens_tags) if tg == b]
        i_words = [w for w, tg in enumerate(tokens_tags) if tg == i]

        boundary_o_words: List[int] = []
        for w, tg in enumerate(tokens_tags):
            if tg != "O":
                continue
            left_ok = w > 0 and (tokens_tags[w - 1] == b or tokens_tags[w - 1] == i)
            right_ok = w + 1 < len(tokens_tags) and (tokens_tags[w + 1] == b or tokens_tags[w + 1] == i)
            if left_ok or right_ok:
                boundary_o_words.append(w)

        def _mean_prob(word_idxs: List[int], class_id: int) -> float:
            if not word_idxs:
                return 0.0
            tok_pos = [word_to_token_pos[w] for w in word_idxs]
            return float(np.mean([probs[p, class_id] for p in tok_pos]))

        out[k, 0] = _mean_prob(b_words, b_id)
        out[k, 1] = _mean_prob(i_words, i_id)
        out[k, 2] = _mean_prob(boundary_o_words, o_id)

    return out.reshape(-1)  # (3K,)


@torch.inference_mode()
def _compute_p_for_one_example(
    ner_model: AutoModelForTokenClassification,
    ner_tok: AutoTokenizer,
    tokens: List[str],
    tags: List[str],
    types: List[str],
    label2id: Dict[str, int],
    device: torch.device,
) -> np.ndarray:
    enc, word_to_token_pos = _encode_tokens_and_tags_first_subword(tokens, tags, ner_tok, label2id)
    enc = {k: v.to(device) for k, v in enc.items()}

    out = ner_model(
        input_ids=enc["input_ids"],
        attention_mask=enc.get("attention_mask", None),
    )
    logits = out.logits[0].detach().float().cpu().numpy()  # (T,C)
    probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()
    return _build_boundary_behavior_p_vector(
        probs=probs,
        tokens_tags=tags,
        word_to_token_pos=word_to_token_pos,
        types=types,
        label2id=label2id,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_file", required=True, help="Path to training JSONL (one object per line).")
    ap.add_argument("--plan_file", required=True)
    ap.add_argument("--output_file", required=True, help="Output JSONL path (recommended *.jsonl).")

    ap.add_argument("--model_path", required=True)  # LLM
    ap.add_argument(
        "--llm_family",
        type=str,
        default="auto",
        choices=["auto", "qwen", "phi"],
        help="Tokenizer chat_template logic switch: qwen may use enable_thinking; phi uses standard chat format.",
    )
    ap.add_argument("--embedding_model_path", required=True)  # diversity scoring
    ap.add_argument("--embed_batch_size", type=int, default=64)

    ap.add_argument("--id_column", default="doc_id")
    ap.add_argument("--tokens_column", default="tokens")
    ap.add_argument("--tags_column", default="ner_tags")
    ap.add_argument(
        "--extra_tag_columns",
        default="",
        help="Comma-separated additional tag columns aligned with tokens (e.g., entity_tags).",
    )

    ap.add_argument("--num_candidates", type=int, default=24)

    ap.add_argument("--max_new_tokens", type=int, default=128)

    # Qwen3 non-thinking recommended defaults: T=0.7, TopP=0.8, TopK=20, MinP=0
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top_p", type=float, default=0.8)
    ap.add_argument("--top_k", type=int, default=20)
    ap.add_argument("--min_p", type=float, default=0.0)

    ap.add_argument(
        "--enable_thinking",
        action="store_true",
        help="Enable Qwen3 thinking mode (<think>...</think>). Default: off.",
    )

    ap.add_argument(
        "--max_out_tokens",
        type=int,
        default=0,
        help="Hard cap on LLM output template token length; 0 means no cap.",
    )

    # ---- NEW: export artifacts + refs + p-consistency + joint score ----
    ap.add_argument("--export_dir", required=True, help="Directory with ids.npy/y.npy/p.npy/loss.npy/y_schema.json.")
    ap.add_argument("--ner_model_path", required=True, help="Token-classification model path for computing candidate p.")
    ap.add_argument("--ref_k", type=int, default=3)
    ap.add_argument("--pred_sim_threshold", type=float, default=0.0)

    args = ap.parse_args()

    if args.num_candidates <= 0:
        raise ValueError("--num_candidates must be > 0")
    if args.embed_batch_size <= 0:
        raise ValueError("--embed_batch_size must be > 0")
    if args.ref_k < 0:
        raise ValueError("--ref_k must be >= 0")

    train_rows = _load_jsonl_records(args.train_file)

    id2rec: Dict[str, Dict[str, Any]] = {}
    existing_ids: set[str] = set()
    uid2text: Dict[str, str] = {}
    uid_is_aug: Dict[str, bool] = {}

    extra_cols: List[str] = []
    if args.extra_tag_columns.strip():
        extra_cols = [c.strip() for c in args.extra_tag_columns.split(",") if c.strip()]

    for r in train_rows:
        if args.id_column not in r:
            raise KeyError(f"ID column '{args.id_column}' missing from training data.")
        rid = str(r[args.id_column])
        if rid in id2rec:
            raise ValueError(f"Duplicate id in train_file: {rid}")
        id2rec[rid] = r
        existing_ids.add(rid)
        uid_is_aug[rid] = bool(r.get("is_augmented", False))

        if args.tokens_column not in r:
            raise KeyError(f"tokens_column '{args.tokens_column}' missing for id={rid}")
        if args.tags_column not in r:
            raise KeyError(f"tags_column '{args.tags_column}' missing for id={rid}")

        toks = r[args.tokens_column]
        tags = r[args.tags_column]
        if not isinstance(toks, list) or not all(isinstance(x, str) for x in toks):
            raise ValueError(f"id={rid} tokens must be List[str].")
        if not isinstance(tags, list) or not all(isinstance(x, str) for x in tags):
            raise ValueError(f"id={rid} ner_tags must be List[str].")
        if len(toks) != len(tags):
            raise ValueError(f"id={rid} len(tokens) != len(ner_tags): {len(toks)} vs {len(tags)}")

        for c in extra_cols:
            if c in r:
                v = r[c]
                if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
                    raise ValueError(f"id={rid} extra tag column '{c}' must be List[str] if present.")
                if len(v) != len(toks):
                    raise ValueError(f"id={rid} len(tokens) != len({c}): {len(toks)} vs {len(v)}")

        uid2text[rid] = _tokens_to_text(toks)

    plan_raw = _read_json(args.plan_file)
    if not isinstance(plan_raw, dict):
        raise ValueError("plan_file must be a JSON object: {id: count, ...}")

    plan: Dict[str, int] = {}
    for k, v in plan_raw.items():
        c = int(v)
        if c < 0:
            raise ValueError(f"Bad plan count (negative): {k} -> {c}")
        if c > 0:
            plan[str(k)] = c

    # ---- load export artifacts (aligned) ----
    ids_path = os.path.join(args.export_dir, "ids.npy")
    y_path = os.path.join(args.export_dir, "y.npy")
    p_path = os.path.join(args.export_dir, "p.npy")
    loss_path = os.path.join(args.export_dir, "loss.npy")
    y_schema_path = os.path.join(args.export_dir, "y_schema.json")

    if not os.path.exists(ids_path):
        raise FileNotFoundError(f"Missing {ids_path}")
    if not os.path.exists(y_path):
        raise FileNotFoundError(f"Missing {y_path}")
    if not os.path.exists(p_path):
        raise FileNotFoundError(f"Missing {p_path}")
    if not os.path.exists(loss_path):
        raise FileNotFoundError(f"Missing {loss_path}")
    if not os.path.exists(y_schema_path):
        raise FileNotFoundError(f"Missing {y_schema_path}")

    aligned_ids = np.load(ids_path, allow_pickle=True)
    y_count = np.load(y_path, allow_pickle=True)
    p = np.load(p_path).astype(np.float32)
    per_sample_loss = np.load(loss_path).astype(np.float32)
    y_schema = _read_json(y_schema_path)

    if aligned_ids.ndim != 1:
        raise ValueError(f"export ids.npy must be 1-D, got {aligned_ids.shape}")
    if y_count.ndim != 2:
        raise ValueError(f"export y.npy must be 2-D (N,K), got {y_count.shape}")
    if p.ndim != 2:
        raise ValueError(f"export p.npy must be 2-D (N,D), got {p.shape}")
    if per_sample_loss.ndim != 1:
        raise ValueError(f"export loss.npy must be 1-D (N,), got {per_sample_loss.shape}")
    if not (len(aligned_ids) == y_count.shape[0] == p.shape[0] == per_sample_loss.shape[0]):
        raise ValueError("export ids/y/p/loss length mismatch")
    if not np.isfinite(p).all():
        raise ValueError("export p contains NaN/Inf")
    if not np.isfinite(per_sample_loss).all():
        raise ValueError("export loss contains NaN/Inf")

    if not isinstance(y_schema, dict) or "types" not in y_schema or not isinstance(y_schema["types"], list):
        raise ValueError("export y_schema.json must contain {'types': [...]}")

    types: List[str] = [str(x) for x in y_schema["types"]]
    K = len(types)
    if y_count.shape[1] != K:
        raise ValueError(f"export y.npy K mismatch: y.shape[1]={y_count.shape[1]} vs len(types)={K}")

    aligned_ids_str = [str(x) for x in aligned_ids.tolist()]
    uid2pos: Dict[str, int] = {}
    for i, uid in enumerate(aligned_ids_str):
        if uid in uid2pos:
            raise ValueError(f"Duplicate uid in export ids.npy: {uid}")
        uid2pos[uid] = i

    missing_in_train = [uid for uid in aligned_ids_str if uid not in id2rec]
    if missing_in_train:
        raise ValueError(f"{len(missing_in_train)} export ids not found in train_file. Example: {missing_in_train[:5]}")

    primary_types = [_primary_type_from_ycount(y_count[i], types) for i in range(len(aligned_ids_str))]
    p_norm = _row_l2_normalize(p.astype(np.float32))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] device={device}")
    print(f"[INFO] train_records={len(train_rows)} plan_items={len(plan)} export_N={len(aligned_ids_str)}")

    llm_family = args.llm_family
    if llm_family == "auto":
        llm_family = _infer_llm_family(args.model_path)
    if llm_family == "phi" and args.enable_thinking:
        print("[WARN] enable_thinking is ignored for llm_family=phi")
    print(f"[INFO] llm_family={llm_family} llm_model_path={args.model_path}")

    print("[INFO] Loading LLM tokenizer/model ...")
    llm_tok = AutoTokenizer.from_pretrained(args.model_path, use_fast=True)
    llm = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype="auto",
        device_map="auto" if device.type == "cuda" else None,
    )
    llm.eval()

    llm_tok.padding_side = "left"
    if llm_tok.pad_token_id is None:
        if llm_tok.eos_token is None:
            raise ValueError("Tokenizer missing both pad_token and eos_token; cannot pad inputs safely.")
        llm_tok.pad_token = llm_tok.eos_token

    print("[INFO] Loading embedding tokenizer/model ...")
    emb_tok = AutoTokenizer.from_pretrained(args.embedding_model_path, use_fast=True)
    emb_model = AutoModel.from_pretrained(
        args.embedding_model_path,
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
    ).to(device)
    emb_model.eval()

    print("[INFO] Loading NER tokenizer/model for p-sim ...")
    ner_tok = AutoTokenizer.from_pretrained(args.ner_model_path, use_fast=True)
    ner_model = AutoModelForTokenClassification.from_pretrained(
        args.ner_model_path,
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
    ).to(device)
    ner_model.eval()
    if not hasattr(ner_model.config, "label2id") or not isinstance(ner_model.config.label2id, dict):
        raise ValueError("NER model config must have label2id.")
    label2id: Dict[str, int] = {str(k): int(v) for k, v in ner_model.config.label2id.items()}

    new_rows: List[Dict[str, Any]] = []

    plan_ids = sorted(plan.keys())
    for uid in plan_ids:
        if uid not in id2rec:
            raise ValueError(f"[FATAL] uid={uid} not found in train_file")
        if uid not in uid2pos:
            raise ValueError(f"[FATAL] uid={uid} not found in export ids.npy")

        want = int(plan[uid])
        seed = id2rec[uid]
        seed_tokens: List[str] = seed[args.tokens_column]
        seed_tags: List[str] = seed[args.tags_column]

        seed_pos = int(uid2pos[uid])
        seed_label = primary_types[seed_pos]
        seed_p = p_norm[seed_pos]

        # ---- refs: same label, high loss, non-augmented ----
        refs_block = "(none)"
        if args.ref_k > 0 and seed_label != "NONE":
            cand_ref_pos = [
                i
                for i, u in enumerate(aligned_ids_str)
                if (primary_types[i] == seed_label and not uid_is_aug[u] and u != uid)
            ]
            if cand_ref_pos:
                cand_ref_pos.sort(key=lambda i: float(per_sample_loss[i]), reverse=True)
                top_pos = cand_ref_pos[: int(args.ref_k)]
                refs_lines: List[str] = []
                for i in top_pos:
                    rid = aligned_ids_str[i]
                    rec = id2rec[rid]
                    rtoks = rec[args.tokens_column]
                    rtags = rec[args.tags_column]
                    masked = _mask_entities_for_ref(rtoks, rtags, max_tokens=REF_TRUNC_TOKENS)
                    refs_lines.append(f"- {masked}")
                refs_block = "\n".join(refs_lines)

        template_tokens, entities = _build_template_with_placeholders(seed_tokens, seed_tags)
        placeholders = [str(e["placeholder"]) for e in entities]

        placeholders_block = _format_placeholders_block(entities)
        seed_tokens_block = _format_seed_tokens(template_tokens)

        prompt = PROMPT_TEMPLATE.format(
            refs_block=refs_block,
            placeholders_block=placeholders_block,
            seed_tokens_block=seed_tokens_block,
        )

        messages = [
            {"role": "system", "content": "You follow hard constraints strictly."},
            {"role": "user", "content": prompt},
        ]

        text = _apply_chat_template_compat(
            llm_tok,
            messages,
            add_generation_prompt=True,
            llm_family=llm_family,
            enable_thinking=bool(args.enable_thinking) if llm_family == "qwen" else False,
        )
        enc = llm_tok([text], return_tensors="pt", padding=True, truncation=False)
        enc = enc.to(llm.device) if device.type == "cuda" else enc.to(device)

        gen_kwargs = dict(
            input_ids=enc.input_ids,
            attention_mask=enc.attention_mask,
            do_sample=True,
            temperature=float(args.temperature),
            top_p=float(args.top_p),
            max_new_tokens=int(args.max_new_tokens),
            num_return_sequences=int(args.num_candidates),
            pad_token_id=llm_tok.pad_token_id,
            eos_token_id=llm_tok.eos_token_id,
        )
        if llm_family == "qwen":
            gen_kwargs["top_k"] = int(args.top_k)
            gen_kwargs["min_p"] = float(args.min_p)
        gen = llm.generate(**gen_kwargs)

        prompt_len = int(enc.input_ids.shape[1])

        cand_final_tokens: List[List[str]] = []
        cand_final_tags: List[List[str]] = []
        cand_extra_cols: List[Dict[str, List[str]]] = []
        cand_template_tokens: List[List[str]] = []
        seen = set()

        for i in range(gen.shape[0]):
            out_ids = gen[i, prompt_len:]
            out = llm_tok.decode(out_ids, skip_special_tokens=True)
            out = _normalize_ws(_first_line_only(out))
            toks = _safe_split_tokens(out)

            ok, reason = _validate_template_output_tokens(
                cand_tokens=toks,
                placeholders=placeholders,
                entities=entities,
                max_out_tokens=int(args.max_out_tokens),
            )
            if not ok:
                print(f"[REJECT] uid={uid} cand={i} reason={reason}")
                continue

            key = " ".join(toks)
            if key in seen:
                print(f"[REJECT] uid={uid} cand={i} reason=duplicate_exact")
                continue
            seen.add(key)

            overlap = _ngram_overlap_ratio(
                seed_tokens=template_tokens,
                cand_tokens=toks,
                placeholders=placeholders,
                n=NGRAM_N,
            )
            if overlap >= float(NGRAM_OVERLAP_THR):
                print(
                    f"[REJECT] uid={uid} cand={i} reason=ngram_overlap n={NGRAM_N} "
                    f"ratio={overlap:.4f} thr={NGRAM_OVERLAP_THR}"
                )
                continue

            final_tokens, final_tags = _expand_placeholders_to_ner(toks, entities)

            extra_rebuilt: Dict[str, List[str]] = {}
            for c in extra_cols:
                if c not in seed:
                    continue
                seed_col: List[str] = seed[c]
                rebuilt: List[str] = []
                ph2span = {str(e["placeholder"]): (int(e["start"]), int(e["end"])) for e in entities}

                for tok2 in toks:
                    if tok2 in ph2span:
                        s, e = ph2span[tok2]
                        rebuilt.extend(seed_col[s:e])
                    else:
                        rebuilt.append("O")
                if len(rebuilt) != len(final_tokens):
                    raise ValueError(f"Internal error rebuilding extra tag column '{c}' for uid={uid}.")
                extra_rebuilt[c] = rebuilt

            cand_final_tokens.append(final_tokens)
            cand_final_tags.append(final_tags)
            cand_extra_cols.append(extra_rebuilt)
            cand_template_tokens.append(toks)

        if len(cand_final_tokens) == 0:
            print(f"[WARN] uid={uid} reason=no_valid_candidates want={want}")
            continue

        # ---- compute pred_sim via p vectors; filter by threshold ----
        cand_p_list: List[np.ndarray] = []
        keep_idx: List[int] = []
        for j in range(len(cand_final_tokens)):
            try:
                cand_p = _compute_p_for_one_example(
                    ner_model=ner_model,
                    ner_tok=ner_tok,
                    tokens=cand_final_tokens[j],
                    tags=cand_final_tags[j],
                    types=types,
                    label2id=label2id,
                    device=device,
                )
            except Exception as e:
                print(f"[REJECT] uid={uid} cand={j} reason=p_compute_error err={type(e).__name__}:{e}")
                continue

            cand_p_list.append(cand_p)
            keep_idx.append(j)

        if not keep_idx:
            print(f"[WARN] uid={uid} reason=no_candidates_after_p_compute want={want}")
            continue

        cand_p_mat = np.vstack(cand_p_list).astype(np.float32)
        cand_p_norm = _row_l2_normalize(cand_p_mat)
        pred_sim = cand_p_norm @ seed_p.astype(np.float32)

        keep2: List[int] = []
        pred_sim2: List[float] = []
        for local_i, j in enumerate(keep_idx):
            ps = float(pred_sim[local_i])
            if args.pred_sim_threshold > 0.0 and ps < float(args.pred_sim_threshold):
                print(f"[REJECT] uid={uid} cand={j} reason=pred_sim_below_thr pred_sim={ps:.4f} thr={args.pred_sim_threshold}")
                continue
            keep2.append(j)
            pred_sim2.append(ps)

        if not keep2:
            print(f"[WARN] uid={uid} reason=no_candidates_after_pred_sim_filter want={want}")
            continue

        # align all candidate arrays to keep2
        kept_tokens = [cand_final_tokens[j] for j in keep2]
        kept_tags = [cand_final_tags[j] for j in keep2]
        kept_extra = [cand_extra_cols[j] for j in keep2]
        kept_template = [cand_template_tokens[j] for j in keep2]
        pred_sim2 = np.array(pred_sim2, dtype=np.float32)

        need = min(want, len(kept_tokens))

        # ---- semantic diversity (template-level; placeholders included) ----
        seed_vec = _bge_encode_cls(
            model=emb_model,
            tokenizer=emb_tok,
            texts=[_tokens_to_text(template_tokens)],
            batch_size=1,
            device=device,
        )[0]

        cand_texts = [_tokens_to_text(toks) for toks in kept_template]
        cand_vecs = _bge_encode_cls(
            model=emb_model,
            tokenizer=emb_tok,
            texts=cand_texts,
            batch_size=int(args.embed_batch_size),
            device=device,
        )
        sem_sim = cand_vecs @ seed_vec
        sem_div = (1.0 - sem_sim).astype(np.float32)

        # Two-stage objective: maximize diversity, tie-break by pred_sim.
        order = np.lexsort((-pred_sim2, -sem_div))
        chosen_local = order[:need].tolist()

        start_j = 0
        while f"{uid}__aug{start_j}" in existing_ids:
            start_j += 1
        if start_j > 0:
            print(f"[WARN] uid={uid} aug_id_offset={start_j} (collision_avoided)")

        for out_j, local_idx in enumerate(chosen_local):
            new_id = f"{uid}__aug{start_j + out_j}"
            if new_id in existing_ids:
                raise ValueError(f"Unexpected id collision: {new_id}")
            existing_ids.add(new_id)

            new_rec = dict(seed)
            new_rec[args.id_column] = new_id
            new_rec["is_augmented"] = True
            new_rec["aug_source_id"] = uid

            new_rec[args.tokens_column] = kept_tokens[local_idx]
            new_rec[args.tags_column] = kept_tags[local_idx]

            for c in extra_cols:
                if c in kept_extra[local_idx]:
                    new_rec[c] = kept_extra[local_idx][c]

            new_rows.append(new_rec)

        print(
            f"[OK] uid={uid} label={seed_label} want={want} valid={len(cand_final_tokens)} "
            f"kept={len(kept_tokens)} chosen={len(chosen_local)} "
            f"pred_sim_mean={float(np.mean(pred_sim2)):.4f} sem_div_mean={float(np.mean(sem_div)):.4f}"
        )

    out_rows = train_rows + new_rows
    _write_jsonl_records(args.output_file, out_rows)
    print(f"[DONE] wrote={args.output_file} total_records={len(out_rows)} new_records={len(new_rows)}")


if __name__ == "__main__":
    main()
