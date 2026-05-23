# CLS_Method/augment.py
import argparse
import json
import os
from typing import Any, Dict, List

import numpy as np
import torch
import transformers
from transformers import (
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)


PROMPT_TEMPLATE = (
    "You are generating data augmentation for a text classification task.\n"
    "Label of the seed sample: {label}\n\n"
    "Hard constraints:\n"
    "- Output ONLY one final text.\n"
    "- One line only. No quotes. No prefixes. No explanations.\n"
    "- Max length: {max_chars_cap} characters.\n\n"
    "Required transformations (must do BOTH):\n"
    "1) Sentence-structure transformation (change syntax/order; do NOT just swap a few words).\n"
    "2) Entity substitution with same-type entities (person->person, city->city, org->org, group->group, etc.).\n\n"
    "Notes:\n"
    "- You MAY introduce new details, but the final text must still belong to label '{label}'.\n"
    "- Use the reference examples to borrow entities/structures, but do NOT copy any full sentence.\n\n"
    "Seed text:\n"
    "{seed}\n\n"
    "Reference examples (same label, high-loss; for style/entity ideas):\n"
    "{refs}\n\n"
    "Write the new text now:"
)


def _read_json_any(path: str) -> Any:
    with open(path, "r") as f:
        try:
            return json.load(f)
        except json.JSONDecodeError:
            f.seek(0)
            return [json.loads(line) for line in f if line.strip()]


def _load_json_list(path: str) -> List[Dict[str, Any]]:
    raw = _read_json_any(path)
    if not isinstance(raw, list):
        raise ValueError(f"train_file must be a JSON list of objects: {path}")
    out: List[Dict[str, Any]] = []
    for i, r in enumerate(raw):
        if not isinstance(r, dict):
            raise ValueError(f"train_file must contain dict records; bad index={i}")
        out.append(r)
    return out


def _write_json_list(path: str, rows: List[Dict[str, Any]]) -> None:
    with open(path, "w") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)


def _normalize_ws(s: str) -> str:
    return " ".join(str(s).strip().split())


def _first_line_only(s: str) -> str:
    s = str(s)
    s = s.splitlines()[0] if s.splitlines() else s
    s = s.strip()
    while len(s) >= 2 and ((s[0] == s[-1]) and s[0] in ("'", '"', "`")):
        s = s[1:-1].strip()
    return s


def _load_is_augmented_map(train_rows: List[Dict[str, Any]], id_column: str) -> Dict[str, bool]:
    out: Dict[str, bool] = {}
    for r in train_rows:
        if id_column not in r:
            raise KeyError(f"ID column '{id_column}' missing from training data.")
        rid = str(r[id_column])
        flag = bool(r.get("is_augmented", False)) or ("__aug" in rid)
        out[rid] = flag
    return out


def _compute_per_sample_loss(logits: np.ndarray, y: np.ndarray, is_multi_label: bool) -> np.ndarray:
    if is_multi_label:
        x = logits.astype(np.float32)
        t = y.astype(np.float32)
        loss = np.maximum(x, 0.0) - x * t + np.log1p(np.exp(-np.abs(x)))
        return loss.mean(axis=1).astype(np.float32)

    x = logits.astype(np.float32)
    y_int = y.astype(np.int64)
    x = x - x.max(axis=1, keepdims=True)
    logsumexp = np.log(np.exp(x).sum(axis=1, keepdims=True))
    log_probs = x - logsumexp
    n = log_probs.shape[0]
    return (-log_probs[np.arange(n), y_int]).astype(np.float32)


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


@torch.inference_mode()
def _clf_predict(
    model: AutoModelForSequenceClassification,
    tokenizer: AutoTokenizer,
    texts: List[str],
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    preds: List[torch.Tensor] = []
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
        logits = model(**enc).logits
        preds.append(logits.detach().cpu())
    return torch.cat(preds, dim=0)


def _probs_from_logits(logits: torch.Tensor, is_multi_label: bool) -> np.ndarray:
    if logits.ndim != 2:
        raise ValueError("logits must be 2D [N, C].")
    if is_multi_label:
        p = torch.sigmoid(logits)
    else:
        p = torch.softmax(logits, dim=1)
    return p.detach().cpu().numpy().astype(np.float32)


def _cosine_sim_rows(mat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    if mat.ndim != 2:
        raise ValueError("mat must be 2D [N, C].")
    if vec.ndim != 1:
        raise ValueError("vec must be 1D [C].")
    if mat.shape[1] != vec.shape[0]:
        raise ValueError("mat dim != vec dim.")
    mat_norm = np.linalg.norm(mat, axis=1)
    vec_norm = float(np.linalg.norm(vec))
    if vec_norm == 0.0:
        raise ValueError("vec norm is zero.")
    if np.any(mat_norm == 0.0):
        raise ValueError("some row norms are zero.")
    return (mat @ vec) / (mat_norm * vec_norm)


def _same_label_mask(y: np.ndarray, seed_pos: int, is_multi_label: bool) -> np.ndarray:
    n = y.shape[0]
    if is_multi_label:
        seed = y[seed_pos]
        if seed.ndim != 1:
            raise ValueError("Multi-label y must be 2D [N, C].")
        eq = np.all(y == seed[None, :], axis=1)
        if eq.shape[0] != n:
            raise ValueError("Label mask shape mismatch.")
        return eq
    seed = int(y[seed_pos])
    return (y.astype(np.int64) == seed)

def _infer_llm_family(model_path: str) -> str:
    s = str(model_path).lower()
    if "qwen" in s:
        return "qwen"
    if "phi-4" in s or "phi4" in s or "microsoft/phi" in s:
        return "phi"
    return "qwen"  # 保守默认：按你当前逻辑走

def _apply_chat_template_compat(tok, messages, add_generation_prompt: bool, llm_family: str) -> str:
    """
    Qwen: 尝试 enable_thinking=False（如果 tokenizer 支持）
    Phi/其他: 标准 apply_chat_template（不带 enable_thinking）
    失败：直接抛错（不做手拼兜底）
    """
    kwargs = dict(tokenize=False, add_generation_prompt=add_generation_prompt)

    if not hasattr(tok, "apply_chat_template"):
        raise RuntimeError(
            "Tokenizer has no apply_chat_template(). "
            f"(llm_family={llm_family}, tokenizer={getattr(tok, 'name_or_path', None)}, transformers={transformers.__version__}) "
            "Please upgrade transformers, or use a model/tokenizer that provides a chat template."
        )

    if llm_family == "qwen":
        try:
            return tok.apply_chat_template(messages, **kwargs, enable_thinking=False)
        except TypeError:
            # tokenizer 不支持 enable_thinking，就降级为标准调用
            return tok.apply_chat_template(messages, **kwargs)
        except Exception as e:
            raise RuntimeError(
                f"apply_chat_template failed for llm_family=qwen "
                f"(tokenizer={getattr(tok, 'name_or_path', None)}, transformers={transformers.__version__}): {e}"
            ) from e

    # phi / other: 严格不传 enable_thinking
    try:
        return tok.apply_chat_template(messages, **kwargs)
    except Exception as e:
        raise RuntimeError(
            f"apply_chat_template failed for llm_family={llm_family} "
            f"(tokenizer={getattr(tok, 'name_or_path', None)}, transformers={transformers.__version__}): {e}"
        ) from e


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_file", required=True)
    ap.add_argument("--plan_file", required=True)
    ap.add_argument("--output_file", required=True)

    ap.add_argument("--model_path", required=True)  # LLM
    ap.add_argument("--llm_family", type=str, default="auto",
                    choices=["auto","qwen","phi"],
                    help="Tokenizer chat_template logic switch: qwen uses enable_thinking=False if available; phi uses standard chat format.")
    ap.add_argument("--embedding_model_path", required=True)  # for diversity
    ap.add_argument("--cls_model_path", required=True)  # filter by same classifier

    ap.add_argument("--export_dir", required=True)
    ap.add_argument("--text_column", required=True)
    ap.add_argument("--id_column", required=True)
    ap.add_argument("--label_field", required=True)

    ap.add_argument("--ref_k", type=int, default=5)
    ap.add_argument("--num_candidates", type=int, default=24)
    ap.add_argument("--max_chars_cap", type=int, default=280)

    ap.add_argument("--embed_batch_size", type=int, default=64)
    ap.add_argument("--cls_batch_size", type=int, default=64)
    ap.add_argument("--w_pred_sim", type=float, default=1.0)
    ap.add_argument("--w_sem_div", type=float, default=1.0)

    ap.add_argument("--max_new_tokens", type=int, default=96)
    ap.add_argument("--temperature", type=float, default=0.85)
    ap.add_argument("--top_p", type=float, default=0.95)

    args = ap.parse_args()

    if args.ref_k <= 0:
        raise ValueError("--ref_k must be > 0")
    if args.num_candidates <= 0:
        raise ValueError("--num_candidates must be > 0")
    if args.max_chars_cap <= 0:
        raise ValueError("--max_chars_cap must be > 0")
    if args.w_pred_sim < 0:
        raise ValueError("--w_pred_sim must be >= 0")
    if args.w_sem_div < 0:
        raise ValueError("--w_sem_div must be >= 0")

    train_rows = _load_json_list(args.train_file)
    is_aug_map = _load_is_augmented_map(train_rows, args.id_column)

    id2rec: Dict[str, Dict[str, Any]] = {}
    for r in train_rows:
        rid = str(r[args.id_column])
        if rid in id2rec:
            raise ValueError(f"Duplicate id in train_file: {rid}")
        id2rec[rid] = r

    plan_raw = _read_json_any(args.plan_file)
    if not isinstance(plan_raw, dict):
        raise ValueError("plan_file must be a JSON object: {id: count, ...}")
    plan: Dict[str, int] = {}
    for k, v in plan_raw.items():
        try:
            plan[str(k)] = int(v)
        except Exception as e:
            raise ValueError(f"Bad plan entry: {k} -> {v}") from e

    export_ids_path = os.path.join(args.export_dir, "ids.npy")
    export_logits_path = os.path.join(args.export_dir, "logits.npy")
    export_y_path = os.path.join(args.export_dir, "y.npy")

    if not os.path.isfile(export_ids_path):
        raise ValueError(f"Missing export ids.npy: {export_ids_path}")
    if not os.path.isfile(export_logits_path):
        raise ValueError(f"Missing export logits.npy: {export_logits_path}")
    if not os.path.isfile(export_y_path):
        raise ValueError(f"Missing export y.npy: {export_y_path}")

    export_ids = np.load(export_ids_path, allow_pickle=True)
    export_logits = np.load(export_logits_path)
    export_y = np.load(export_y_path)

    if export_ids.ndim != 1:
        raise ValueError("export ids.npy must be 1D.")
    if export_logits.shape[0] != export_ids.shape[0]:
        raise ValueError("export logits.npy rows must match ids.npy length.")
    if export_y.shape[0] != export_ids.shape[0]:
        raise ValueError("export y.npy rows must match ids.npy length.")

    is_multi_label = (export_y.ndim == 2)
    per_sample_loss = _compute_per_sample_loss(export_logits, export_y, is_multi_label=is_multi_label)

    id2pos: Dict[str, int] = {}
    for i, rid in enumerate(export_ids.tolist()):
        sid = str(rid)
        if sid in id2pos:
            raise ValueError(f"Duplicate id in export ids.npy: {sid}")
        id2pos[sid] = i

    aug_mask = np.zeros(export_ids.shape[0], dtype=bool)
    for i, rid in enumerate(export_ids.tolist()):
        aug_mask[i] = bool(is_aug_map.get(str(rid), False))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    llm_family = args.llm_family
    if llm_family == "auto":
        llm_family = _infer_llm_family(args.model_path)

    print(f"[INFO] device={device}")
    print(f"[INFO] is_multi_label={is_multi_label}")
    print(f"[INFO] train_records={len(train_rows)}  plan_items={len(plan)}  export_N={export_ids.shape[0]}")
    print(f"[INFO] llm_family={llm_family}  llm_model_path={args.model_path}")

    print("[INFO] Loading LLM tokenizer/model ...")
    llm_tok = AutoTokenizer.from_pretrained(args.model_path, use_fast=True)
    llm = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype="auto",
        device_map="auto" if device.type == "cuda" else None,
    )
    llm.eval()

    print("[INFO] Loading embedding tokenizer/model ...")
    emb_tok = AutoTokenizer.from_pretrained(args.embedding_model_path, use_fast=True)
    emb_model = AutoModel.from_pretrained(args.embedding_model_path)
    emb_model.to(device)
    emb_model.eval()

    print("[INFO] Loading classification tokenizer/model ...")
    cls_tok = AutoTokenizer.from_pretrained(args.cls_model_path, use_fast=True)
    cls_model = AutoModelForSequenceClassification.from_pretrained(args.cls_model_path)
    cls_model.to(device)
    cls_model.eval()

    existing_ids = set(id2rec.keys())
    new_rows: List[Dict[str, Any]] = []

    plan_ids = [pid for pid, c in plan.items() if int(c) > 0]
    plan_ids.sort()

    for uid in plan_ids:
        want = int(plan[uid])
        need = want

        if uid not in id2rec:
            raise ValueError(f"[FATAL] uid={uid} not found in train_file")
        if uid not in id2pos:
            raise ValueError(f"[FATAL] uid={uid} not found in export ids.npy")

        seed_rec = id2rec[uid]
        if args.text_column not in seed_rec:
            raise KeyError(f"[FATAL] uid={uid} missing text_column={args.text_column}")
        if args.label_field not in seed_rec:
            raise KeyError(f"[FATAL] uid={uid} missing label_field={args.label_field}")

        seed_text = _normalize_ws(seed_rec[args.text_column])
        if not seed_text:
            raise ValueError(f"[FATAL] uid={uid} seed_text empty after normalization")
        seed_label_str = str(seed_rec[args.label_field])

        seed_pos = int(id2pos[uid])
        same_label = _same_label_mask(export_y, seed_pos, is_multi_label=is_multi_label)
        cand_pos = np.where((~aug_mask) & same_label)[0]
        cand_pos = cand_pos[cand_pos != seed_pos]

        have = int(cand_pos.shape[0])
        use_k = min(have, int(args.ref_k))
        if use_k == 0:
            print(f"[WARN] uid={uid} same-label refs=0 (ref_k={args.ref_k}); proceeding with empty refs")
            top_pos = []
        else:
            if have < int(args.ref_k):
                print(f"[WARN] uid={uid} same-label refs short: have={have} need={int(args.ref_k)} using={use_k}")
            order = np.argsort(-per_sample_loss[cand_pos])
            top_pos = cand_pos[order[:use_k]].tolist()

        ref_texts: List[str] = []
        for p in top_pos:
            rid = str(export_ids[p])
            if rid not in id2rec:
                raise ValueError(f"[FATAL] uid={uid} ref id missing from train_file: {rid}")
            rr = id2rec[rid]
            if args.text_column not in rr:
                raise KeyError(f"[FATAL] uid={uid} ref id={rid} missing text_column={args.text_column}")
            rt = _normalize_ws(rr[args.text_column])
            if not rt:
                raise ValueError(f"[FATAL] uid={uid} ref id={rid} empty text after normalization")
            ref_texts.append(rt)

        refs_block = "\n".join([f"- {t}" for t in ref_texts])

        prompt = PROMPT_TEMPLATE.format(
            label=seed_label_str,
            seed=seed_text,
            refs=refs_block,
            max_chars_cap=args.max_chars_cap,
        )

        messages = [
            {"role": "system", "content": "You are a careful assistant that follows instructions strictly."},
            {"role": "user", "content": prompt},
        ]
        # Decoder-only LLM batch generation: left padding + explicit attention_mask
        llm_tok.padding_side = "left"
        if llm_tok.pad_token_id is None:
            if llm_tok.eos_token is None:
                raise ValueError("Tokenizer missing both pad_token and eos_token; cannot pad inputs safely.")
            llm_tok.pad_token = llm_tok.eos_token

        text = _apply_chat_template_compat(llm_tok, messages, add_generation_prompt=True, llm_family=llm_family)
        enc = llm_tok([text], return_tensors="pt", padding=True, truncation=True)
        if device.type == "cuda":
            enc = enc.to(llm.device)
        else:
            enc = enc.to(device)

        gen = llm.generate(
            input_ids=enc.input_ids,
            attention_mask=enc.attention_mask,
            do_sample=True,
            temperature=float(args.temperature),
            top_p=float(args.top_p),
            # top_k=20, # qwen3-14B only
            max_new_tokens=int(args.max_new_tokens),
            num_return_sequences=int(args.num_candidates),
            pad_token_id=llm_tok.pad_token_id,
            eos_token_id=llm_tok.eos_token_id,
        )

        if gen.ndim != 2:
            raise ValueError("LLM generate output must be 2D [B, T].")

        prompt_len = int(enc.input_ids.shape[1])
        raw_texts: List[str] = []
        for i in range(gen.shape[0]):
            out_ids = gen[i, prompt_len:]
            txt = llm_tok.decode(out_ids, skip_special_tokens=True)
            txt = _normalize_ws(_first_line_only(txt))
            if not txt:
                print(f"[REJECT] uid={uid} cand={i} reason=empty_after_first_line")
                continue
            if len(txt) > int(args.max_chars_cap):
                print(f"[REJECT] uid={uid} cand={i} reason=too_long len={len(txt)} cap={args.max_chars_cap}")
                continue
            raw_texts.append(txt)

        if len(raw_texts) == 0:
            print(f"[WARN] uid={uid} reason=no_candidates_after_hard_filters want={want} need={need}")
            continue

        dedup: List[str] = []
        seen = set()
        for t in raw_texts:
            if t in seen:
                print(f"[REJECT] uid={uid} reason=duplicate_exact text={t[:80]}")
                continue
            seen.add(t)
            dedup.append(t)

        if len(dedup) == 0:
            print(f"[WARN] uid={uid} reason=no_candidates_after_dedup want={want} need={need}")
            continue

        logits_cand = _clf_predict(
            model=cls_model,
            tokenizer=cls_tok,
            texts=dedup,
            batch_size=int(args.cls_batch_size),
            device=device,
        )
        if logits_cand.ndim != 2:
            raise ValueError("Classifier logits must be 2D [N, C].")

        logits_seed = _clf_predict(
            model=cls_model,
            tokenizer=cls_tok,
            texts=[seed_text],
            batch_size=1,
            device=device,
        )
        if logits_seed.ndim != 2 or logits_seed.shape[0] != 1:
            raise ValueError("Seed logits must be 2D [1, C].")

        probs_cand = _probs_from_logits(logits_cand, is_multi_label=is_multi_label)  # [N, C]
        probs_seed = _probs_from_logits(logits_seed, is_multi_label=is_multi_label)[0]  # [C]
        pred_sim = _cosine_sim_rows(probs_cand, probs_seed)  # [N]

        seed_vec = _bge_encode_cls(
            model=emb_model,
            tokenizer=emb_tok,
            texts=[seed_text],
            batch_size=1,
            device=device,
        )[0]
        cand_vecs = _bge_encode_cls(
            model=emb_model,
            tokenizer=emb_tok,
            texts=dedup,
            batch_size=int(args.embed_batch_size),
            device=device,
        )
        if cand_vecs.shape[0] != len(dedup):
            raise ValueError("Embedding rows must match dedup candidates.")

        sem_sim = cand_vecs @ seed_vec  # [N], because vectors already L2-normalized
        sem_div = 1.0 - sem_sim  # [N], bigger = more diverse vs seed

        if pred_sim.shape[0] != sem_div.shape[0]:
            raise ValueError("Score components size mismatch.")

        score = float(args.w_pred_sim) * pred_sim + float(args.w_sem_div) * sem_div

        k_use = min(need, len(dedup))
        if k_use == 0:
            print(f"[WARN] uid={uid} reason=softscore_select_0 want={want} need={need} hard_ok={len(dedup)}")
            continue

        order = np.argsort(-score)
        chosen_idx = order[:k_use].tolist()
        chosen_texts = [dedup[i] for i in chosen_idx]

        pred_sim_mean = float(pred_sim[chosen_idx].mean()) if chosen_idx else float("nan")
        sem_sim_mean = float(sem_sim[chosen_idx].mean()) if chosen_idx else float("nan")
        score_mean = float(score[chosen_idx].mean()) if chosen_idx else float("nan")

        print(
            f"[OK] uid={uid} want={want} need={need} hard_ok={len(dedup)} chosen={len(chosen_texts)} "
            f"pred_sim_mean={pred_sim_mean:.4f} sem_sim_mean={sem_sim_mean:.4f} score_mean={score_mean:.4f}"
        )

        start_j = 0
        while f"{uid}__aug{start_j}" in existing_ids:
            start_j += 1
        if start_j > 0:
            print(f"[WARN] uid={uid} aug_id_offset={start_j} (collision_avoided)")

        for j, txt in enumerate(chosen_texts):
            new_id = f"{uid}__aug{start_j + j}"
            existing_ids.add(new_id)

            new_rec = dict(seed_rec)
            new_rec[args.text_column] = txt
            new_rec[args.id_column] = new_id
            new_rec["is_augmented"] = True
            new_rec["aug_source_id"] = uid
            new_rows.append(new_rec)

    out_rows = train_rows + new_rows
    _write_json_list(args.output_file, out_rows)
    print(f"[DONE] wrote={args.output_file} total_records={len(out_rows)} new_records={len(new_rows)}")


if __name__ == "__main__":
    main()
