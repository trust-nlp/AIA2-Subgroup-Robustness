# NER_Method/train_ner.py

import logging
import json
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Optional
from collections import defaultdict

import datasets
import evaluate
import numpy as np
from datasets import ClassLabel, load_dataset

import transformers
from transformers import (
    AutoConfig,
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    HfArgumentParser,
    PretrainedConfig,
    PreTrainedTokenizerFast,
    Trainer,
    TrainingArguments,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint
from transformers.utils import check_min_version
from transformers.utils.versions import require_version

# Will error if the minimal version of Transformers is not installed. Remove at your own risks.
# check_min_version("4.57.0.dev0")

require_version("datasets>=1.8.0", "To fix: pip install -r examples/pytorch/token-classification/requirements.txt")

logger = logging.getLogger(__name__)


@dataclass
class ModelArguments:
    """
    Arguments pertaining to which model/config/tokenizer we are going to fine-tune from.
    """

    model_name_or_path: str = field(
        metadata={"help": "Path to pretrained model or model identifier from huggingface.co/models"}
    )
    config_name: Optional[str] = field(
        default=None, metadata={"help": "Pretrained config name or path if not the same as model_name"}
    )
    tokenizer_name: Optional[str] = field(
        default=None, metadata={"help": "Pretrained tokenizer name or path if not the same as model_name"}
    )
    cache_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Where do you want to store the pretrained models downloaded from huggingface.co"},
    )
    model_revision: str = field(
        default="main",
        metadata={"help": "The specific model version to use (can be a branch name, tag name or commit id)."},
    )
    token: str = field(
        default=None,
        metadata={
            "help": (
                "The token to use as HTTP bearer authorization for remote files. If not specified, will use the token "
                "generated when running `hf auth login` (stored in `~/.huggingface`)."
            )
        },
    )
    trust_remote_code: bool = field(
        default=False,
        metadata={
            "help": (
                "Whether to trust the execution of code from datasets/models defined on the Hub."
                " This option should only be set to `True` for repositories you trust and in which you have read the"
                " code, as it will execute code present on the Hub on your local machine."
            )
        },
    )
    ignore_mismatched_sizes: bool = field(
        default=False,
        metadata={"help": "Will enable to load a pretrained model whose head dimensions are different."},
    )


@dataclass
class DataTrainingArguments:
    """
    Arguments pertaining to what data we are going to input our model for training and eval.
    """

    task_name: Optional[str] = field(default="ner", metadata={"help": "The name of the task (ner, pos...)."})
    dataset_name: Optional[str] = field(
        default=None, metadata={"help": "The name of the dataset to use (via the datasets library)."}
    )
    dataset_config_name: Optional[str] = field(
        default=None, metadata={"help": "The configuration name of the dataset to use (via the datasets library)."}
    )
    train_file: Optional[str] = field(
        default=None, metadata={"help": "The input training data file (csv / json / jsonl)."}
    )
    validation_file: Optional[str] = field(
        default=None,
        metadata={"help": "An optional input evaluation data file to evaluate on (csv / json / jsonl)."},
    )
    test_file: Optional[str] = field(
        default=None,
        metadata={"help": "An optional input test data file to predict on (csv / json / jsonl)."},
    )
    text_column_name: Optional[str] = field(
        default=None, metadata={"help": "The column name of text to input in the file (csv / json / jsonl)."}
    )
    label_column_name: Optional[str] = field(
        default=None, metadata={"help": "The column name of label to input in the file (csv / json / jsonl)."}
    )
    id_column_name: Optional[str] = field(
        default=None, metadata={"help": "The column name of example id (e.g., doc_id)."}
    )
    subgroup_column_name: Optional[str] = field(
        default=None, metadata={"help": "The column name of subgroup (e.g., source)."}
    )
    export_predictions: bool = field(
        default=False, metadata={"help": "Export example-level ids/logits/y to output_dir/export."}
    )
    overwrite_cache: bool = field(
        default=False, metadata={"help": "Overwrite the cached training and evaluation sets"}
    )
    preprocessing_num_workers: Optional[int] = field(
        default=None,
        metadata={"help": "The number of processes to use for the preprocessing."},
    )
    max_seq_length: int = field(
        default=None,
        metadata={
            "help": (
                "The maximum total input sequence length after tokenization. If set, sequences longer "
                "than this will be truncated, sequences shorter will be padded."
            )
        },
    )
    pad_to_max_length: bool = field(
        default=False,
        metadata={
            "help": (
                "Whether to pad all samples to model maximum sentence length. "
                "If False, will pad the samples dynamically when batching to the maximum length in the batch. More "
                "efficient on GPU but very bad for TPU."
            )
        },
    )
    max_train_samples: Optional[int] = field(
        default=None,
        metadata={
            "help": (
                "For debugging purposes or quicker training, truncate the number of training examples to this "
                "value if set."
            )
        },
    )
    max_eval_samples: Optional[int] = field(
        default=None,
        metadata={
            "help": (
                "For debugging purposes or quicker training, truncate the number of evaluation examples to this "
                "value if set."
            )
        },
    )
    max_predict_samples: Optional[int] = field(
        default=None,
        metadata={
            "help": (
                "For debugging purposes or quicker training, truncate the number of prediction examples to this "
                "value if set."
            )
        },
    )
    label_all_tokens: bool = field(
        default=False,
        metadata={
            "help": (
                "Whether to put the label for one word on all tokens of generated by that word or just on the "
                "one (in which case the other tokens will have a padding index)."
            )
        },
    )
    return_entity_level_metrics: bool = field(
        default=False,
        metadata={"help": "Whether to return all the entity levels during evaluation or just the overall ones."},
    )
    group_column_name: Optional[str] = field(
        default=None,
        metadata={
            "help": "Column name used for slice/group metrics (e.g. 'super_subgroup'). "
                    "If None or not found, group metrics are skipped."
        },
    )

    def __post_init__(self):
        if self.dataset_name is None and self.train_file is None and self.validation_file is None:
            raise ValueError("Need either a dataset name or a training/validation file.")
        else:
            allowed = {"csv", "json", "jsonl"}
            if self.train_file is not None:
                extension = self.train_file.split(".")[-1].lower()
                if extension not in allowed:
                    raise ValueError(f"train_file extension must be one of {sorted(allowed)}, got: {extension}")
            if self.validation_file is not None:
                extension = self.validation_file.split(".")[-1].lower()
                if extension not in allowed:
                    raise ValueError(f"validation_file extension must be one of {sorted(allowed)}, got: {extension}")
            if self.test_file is not None:
                extension = self.test_file.split(".")[-1].lower()
                if extension not in allowed:
                    raise ValueError(f"test_file extension must be one of {sorted(allowed)}, got: {extension}")
        self.task_name = self.task_name.lower()


def main():
    # See all possible arguments in src/transformers/training_args.py
    # or by passing the --help flag to this script.
    # We now keep distinct sets of args, for a cleaner separation of concerns.

    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments))
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        # If we pass only one argument to the script and it's the path to a json file,
        # let's parse it to get our arguments.
        model_args, data_args, training_args = parser.parse_json_file(json_file=os.path.abspath(sys.argv[1]))
    else:
        model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    # Sending telemetry. Tracking the example usage helps us better allocate resources to maintain them. The
    # information sent is the one passed as arguments along with your Python/PyTorch versions.
    # send_example_telemetry("run_ner", model_args, data_args)

    # Setup logging
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    if training_args.should_log:
        # The default of training_args.log_level is passive, so we set log level at info here to have that default.
        transformers.utils.logging.set_verbosity_info()

    log_level = training_args.get_process_log_level()
    logger.setLevel(log_level)
    datasets.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.enable_default_handler()
    transformers.utils.logging.enable_explicit_format()

    # Log on each process the small summary:
    logger.warning(
        f"Process rank: {training_args.local_rank}, device: {training_args.device}, n_gpu: {training_args.n_gpu}, "
        + f"distributed training: {training_args.parallel_mode.value == 'distributed'}, 16-bits training: {training_args.fp16}"
    )
    logger.info(f"Training/evaluation parameters {training_args}")

    # Detecting last checkpoint.
    last_checkpoint = None
    if os.path.isdir(training_args.output_dir) and training_args.do_train and not training_args.overwrite_output_dir:
        last_checkpoint = get_last_checkpoint(training_args.output_dir)
        if last_checkpoint is None and len(os.listdir(training_args.output_dir)) > 0:
            raise ValueError(
                f"Output directory ({training_args.output_dir}) already exists and is not empty. "
                "Use --overwrite_output_dir to overcome."
            )
        elif last_checkpoint is not None and training_args.resume_from_checkpoint is None:
            logger.info(
                f"Checkpoint detected, resuming training at {last_checkpoint}. To avoid this behavior, change "
                "the `--output_dir` or add `--overwrite_output_dir` to train from scratch."
            )

    # Set seed before initializing model.
    set_seed(training_args.seed)

    # Get the datasets: you can either provide your own CSV/JSON/TXT training and evaluation files (see below)
    # or just provide the name of one of the public datasets available on the hub at https://huggingface.co/datasets/
    # (the dataset will be downloaded automatically from the datasets Hub).
    #
    # For CSV/JSON files, this script will use the column called 'text' or the first column if no column called
    # 'text' is found. You can easily tweak this behavior (see below).
    #
    # In distributed training, the load_dataset function guarantee that only one local process can concurrently
    # download the dataset.
    if data_args.dataset_name is not None:
        # Downloading and loading a dataset from the hub.
        raw_datasets = load_dataset(
            data_args.dataset_name,
            data_args.dataset_config_name,
            cache_dir=model_args.cache_dir,
            token=model_args.token,
            trust_remote_code=model_args.trust_remote_code,
        )
    else:
        data_files = {}
        if data_args.train_file is not None:
            data_files["train"] = data_args.train_file
            extension = data_args.train_file.split(".")[-1]
        if data_args.validation_file is not None:
            data_files["validation"] = data_args.validation_file
            extension = data_args.validation_file.split(".")[-1]
        if data_args.test_file is not None:
            data_files["test"] = data_args.test_file
            extension = data_args.test_file.split(".")[-1]
        extension = str(extension).lower()
        dataset_loader = "json" if extension in {"json", "jsonl"} else extension
        raw_datasets = load_dataset(dataset_loader, data_files=data_files, cache_dir=model_args.cache_dir)
    # See more about loading any type of standard or custom dataset (from files, python dict, pandas DataFrame, etc) at
    # https://huggingface.co/docs/datasets/loading_datasets.

    if training_args.do_train:
        column_names = raw_datasets["train"].column_names
        features = raw_datasets["train"].features
    else:
        column_names = raw_datasets["validation"].column_names
        features = raw_datasets["validation"].features

    if data_args.text_column_name is not None:
        text_column_name = data_args.text_column_name
    elif "tokens" in column_names:
        text_column_name = "tokens"
    else:
        text_column_name = column_names[0]

    if data_args.label_column_name is not None:
        label_column_name = data_args.label_column_name
    elif f"{data_args.task_name}_tags" in column_names:
        label_column_name = f"{data_args.task_name}_tags"
    else:
        label_column_name = column_names[1]

    # In the event the labels are not a `Sequence[ClassLabel]`, we will need to go through the dataset to get the
    # unique labels.
    def get_label_list(labels):
        unique_labels = set()
        for label in labels:
            unique_labels = unique_labels | set(label)
        label_list = list(unique_labels)
        label_list.sort()
        return label_list

    _BIO_RE = re.compile(r"^(B|I)-(.+)$")

    def _extract_entity_types_from_id2label(id2label: dict) -> list[str]:
        types = set()
        for _, lab in id2label.items():
            if lab == "O":
                continue
            m = _BIO_RE.match(lab)
            if not m:
                raise ValueError(f"Non-BIO label found in id2label: {lab}")
            types.add(m.group(2))
        out = sorted(types)
        if len(out) == 0:
            raise ValueError("No entity types found (id2label has only 'O'?).")
        return out

    def _build_type_to_label_ids(id2label: dict, types: list[str]) -> dict[str, list[int]]:
        label2id = {v: int(k) for k, v in id2label.items()}
        type2ids: dict[str, list[int]] = {}
        for t in types:
            ids = []
            b = f"B-{t}"
            i = f"I-{t}"
            if b in label2id:
                ids.append(label2id[b])
            if i in label2id:
                ids.append(label2id[i])
            if len(ids) == 0:
                raise ValueError(f"Type '{t}' has no B-/I- label id in id2label.")
            if len(ids) == 1:
                logging.warning("Type '%s' missing one of B/I labels in id2label.", t)
            type2ids[t] = ids
        return type2ids

    def _binary_entropy(p: np.ndarray, eps: float = 1e-12) -> np.ndarray:
        p = np.clip(p, eps, 1.0 - eps)
        return -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))

    def _shift_bool_mask(m: np.ndarray, shift: int) -> np.ndarray:
        # m: (N, L) bool
        out = np.zeros_like(m, dtype=bool)
        if shift == -1:
            out[:, :-1] = m[:, 1:]
        elif shift == 1:
            out[:, 1:] = m[:, :-1]
        else:
            out = m.copy()
        return out

    def build_boundary_behavior_vector(
        predictions: np.ndarray,  # (N, L, C) logits
        label_ids: np.ndarray,  # (N, L) with -100
        id2label: dict,  # model.config.id2label
    ) -> tuple[np.ndarray, dict]:
        """
        Build sample-level "boundary instability signature" vectors p (N, K*3).

        For each entity type t:
        - prob_t(token) = max(P(B-t), P(I-t))
        - boundary = gold_t OR shift_left(gold_t) OR shift_right(gold_t) (then masked by valid tokens)
        - features: [loss_on_gold, entropy_on_boundary, neg_margin_on_boundary]
        """
        if predictions.ndim != 3:
            raise ValueError(f"predictions must be (N,L,C), got {predictions.shape}")
        if label_ids.ndim != 2:
            raise ValueError(f"label_ids must be (N,L), got {label_ids.shape}")
        if predictions.shape[:2] != label_ids.shape:
            raise ValueError(f"predictions/label_ids shape mismatch: {predictions.shape} vs {label_ids.shape}")

        types = _extract_entity_types_from_id2label(id2label)
        type2ids_list = _build_type_to_label_ids(id2label, types)

        x = predictions.astype(np.float32)
        x = x - np.max(x, axis=-1, keepdims=True)
        ex = np.exp(x)
        probs = ex / np.sum(ex, axis=-1, keepdims=True)  # (N, L, C)

        labels = label_ids.astype(np.int64)
        valid = labels != -100
        N, L, C = probs.shape
        K = len(types)

        feats = np.zeros((N, K * 3), dtype=np.float32)

        def _mean_on(mask: np.ndarray, values: np.ndarray) -> np.ndarray:
            # mask/values: (N, L)
            denom = mask.sum(axis=1)
            out = np.zeros((N,), dtype=np.float32)
            ok = denom > 0
            if ok.any():
                out[ok] = (values[ok] * mask[ok]).sum(axis=1) / denom[ok]
            return out

        gold_empty = np.zeros((K,), dtype=np.int64)
        boundary_empty = np.zeros((K,), dtype=np.int64)

        for k, t in enumerate(types):
            ids_t = np.array(type2ids_list[t], dtype=np.int64)
            prob_t = probs[:, :, ids_t].max(axis=2)  # (N, L)

            gold_t = valid & np.isin(labels, ids_t)
            boundary = (gold_t | _shift_bool_mask(gold_t, -1) | _shift_bool_mask(gold_t, 1)) & valid

            mask_other = np.ones((C,), dtype=bool)
            mask_other[ids_t] = False
            max_other = probs[:, :, mask_other].max(axis=2)  # (N, L)

            loss_tok = -np.log(np.clip(prob_t, 1e-12, 1.0))
            ent_tok = _binary_entropy(prob_t)
            neg_margin_tok = -(prob_t - max_other)

            gold_empty[k] = int((gold_t.sum(axis=1) == 0).sum())
            boundary_empty[k] = int((boundary.sum(axis=1) == 0).sum())

            loss_t = _mean_on(gold_t, loss_tok)
            ent_t = _mean_on(boundary, ent_tok)
            neg_margin_t = _mean_on(boundary, neg_margin_tok)

            feats[:, 3 * k + 0] = loss_t
            feats[:, 3 * k + 1] = ent_t
            feats[:, 3 * k + 2] = neg_margin_t

        schema = {
            "types": types,
            "features_per_type": [
                "boundary_loss_on_gold",
                "boundary_entropy_on_boundary",
                "neg_margin_on_boundary",
            ],
            "dim": int(feats.shape[1]),
            "layout": "for each type in types: [loss, entropy, neg_margin]",
        }
        if int(gold_empty.sum()) > 0 or int(boundary_empty.sum()) > 0:
            bad = []
            for k, t in enumerate(types):
                ge = int(gold_empty[k])
                be = int(boundary_empty[k])
                if ge or be:
                    bad.append(f"{t}(gold_empty={ge},boundary_empty={be})")
            logging.warning(
                "[P_EX] Some examples have empty masks; features default to 0 for those examples. %s",
                "; ".join(bad),
            )
        return feats, schema

    def build_type_count_targets(
        label_ids: np.ndarray,  # (N, L) with -100
        id2label: dict,
    ) -> tuple[np.ndarray, dict]:
        """
        Build example-level targets as per-type span counts.

        - y[n,k] = number of contiguous segments of gold tokens whose label is in {B/I of type_k}
        """
        if label_ids.ndim != 2:
            raise ValueError(f"label_ids must be (N,L), got {label_ids.shape}")

        labels = label_ids.astype(np.int64)
        valid = labels != -100
        valid_counts = valid.sum(axis=1)
        if not np.all(valid_counts > 0):
            bad = np.where(valid_counts == 0)[0][:10].tolist()
            raise ValueError(f"Some examples have zero valid tokens (label_ids all -100). Example indices: {bad}")

        types = _extract_entity_types_from_id2label(id2label)
        type2ids_list = _build_type_to_label_ids(id2label, types)
        K = len(types)
        N, L = labels.shape

        y = np.zeros((N, K), dtype=np.int16)

        for k, t in enumerate(types):
            ids_t = np.array(type2ids_list[t], dtype=np.int64)
            in_type = valid & np.isin(labels, ids_t)  # (N, L)

            prev = np.zeros_like(in_type)
            prev[:, 1:] = in_type[:, :-1]
            starts = in_type & (~prev)
            y[:, k] = starts.sum(axis=1).astype(np.int16)

        schema = {
            "types": types,
            "definition": "type-span-count per example",
            "counting": "count contiguous segments of gold tokens whose label is in {B/I of type}",
            "y_shape": [int(N), int(K)],
            "dtype": "int16",
        }
        return y, schema

    def compute_per_sample_loss_from_logits(
        predictions: np.ndarray,  # (N, L, C) logits
        label_ids: np.ndarray,  # (N, L) with -100
    ) -> np.ndarray:
        """
        Compute per-sample token-level cross-entropy loss from logits, masking out label == -100.

        Returns:
            loss: (N,) float32, average NLL over valid tokens for each sample.
        """
        if predictions.ndim != 3:
            raise ValueError(f"predictions must be (N,L,C), got {predictions.shape}")
        if label_ids.ndim != 2:
            raise ValueError(f"label_ids must be (N,L), got {label_ids.shape}")

        N, L, C = predictions.shape
        if label_ids.shape != (N, L):
            raise ValueError(f"label_ids shape mismatch: {label_ids.shape} vs {(N, L)}")

        labels = label_ids.astype(np.int64)
        valid = labels != -100
        valid_counts = valid.sum(axis=1).astype(np.int64)
        if not np.all(valid_counts > 0):
            bad = np.where(valid_counts == 0)[0][:10].tolist()
            raise ValueError(f"Some examples have zero valid tokens (all -100). Example indices: {bad}")

        bad_mask = valid & ((labels < 0) | (labels >= C))
        if np.any(bad_mask):
            idx = np.argwhere(bad_mask)
            ex = idx[:10].tolist()
            raise ValueError(f"Found out-of-range label ids for C={C}. Example positions: {ex}")

        # Avoid invalid gather on masked tokens.
        safe_labels = labels.copy()
        safe_labels[~valid] = 0

        logits = predictions.astype(np.float32)
        # logsumexp over classes (numerically stable)
        m = np.max(logits, axis=2, keepdims=True)
        lse = m + np.log(np.sum(np.exp(logits - m), axis=2, keepdims=True))
        log_probs = logits - lse  # (N, L, C)

        true_logp = np.take_along_axis(log_probs, safe_labels[..., None], axis=2).squeeze(2)  # (N, L)
        nll = -true_logp
        nll[~valid] = 0.0

        loss = nll.sum(axis=1) / valid_counts.astype(np.float32)
        if not np.isfinite(loss).all():
            raise ValueError("per-sample loss contains NaN/Inf")
        return loss.astype(np.float32)

    def export_example_level_artifacts(
        export_dir: str,
        ids: list[str],
        predictions: np.ndarray,  # (N, L, C)
        label_ids: np.ndarray,  # (N, L) with -100
        id2label: dict,
    ) -> None:
        os.makedirs(export_dir, exist_ok=True)
        np.save(os.path.join(export_dir, "ids.npy"), np.array(ids, dtype=object))

        p_ex, _ = build_boundary_behavior_vector(
            predictions=predictions,
            label_ids=label_ids,
            id2label=id2label,
        )
        np.save(os.path.join(export_dir, "p.npy"), p_ex.astype(np.float32))

        y_ex, y_schema = build_type_count_targets(
            label_ids=label_ids,
            id2label=id2label,
        )
        np.save(os.path.join(export_dir, "y.npy"), y_ex.astype(np.int16))
        with open(os.path.join(export_dir, "y_schema.json"), "w") as f:
            json.dump(y_schema, f, indent=2)

        loss_ex = compute_per_sample_loss_from_logits(
            predictions=predictions,
            label_ids=label_ids,
        )
        np.save(os.path.join(export_dir, "loss.npy"), loss_ex.astype(np.float32))

        if not (len(ids) == int(p_ex.shape[0]) == int(y_ex.shape[0]) == int(loss_ex.shape[0])):
            raise ValueError("export artifacts length mismatch")
        if not np.isfinite(p_ex).all():
            raise ValueError("p has NaN/Inf")
        if not np.isfinite(loss_ex).all():
            raise ValueError("loss has NaN/Inf")

        logging.info("[EXPORT] export_dir=%s", export_dir)
        logging.info("[EXPORT] ids=%d p=%s y=%s loss=%s", len(ids), p_ex.shape, y_ex.shape, loss_ex.shape)

    # If the labels are of type ClassLabel, they are already integers and we have the map stored somewhere.
    # Otherwise, we have to get the list of labels manually.
    labels_are_int = isinstance(features[label_column_name].feature, ClassLabel)
    if labels_are_int:
        label_list = features[label_column_name].feature.names
        label_to_id = {i: i for i in range(len(label_list))}
    else:
        # collect labels from all splits (train/validation/test) to avoid KeyError on unseen tags
        all_label_seqs = []
        if "train" in raw_datasets:
            all_label_seqs.extend(raw_datasets["train"][label_column_name])
        if "validation" in raw_datasets:
            all_label_seqs.extend(raw_datasets["validation"][label_column_name])
        if "test" in raw_datasets:
            all_label_seqs.extend(raw_datasets["test"][label_column_name])
        
        label_list = get_label_list(all_label_seqs)
        label_to_id = {l: i for i, l in enumerate(label_list)}

    num_labels = len(label_list)

    # Load pretrained model and tokenizer
    #
    # Distributed training:
    # The .from_pretrained methods guarantee that only one local process can concurrently
    # download model & vocab.
    config = AutoConfig.from_pretrained(
        model_args.config_name if model_args.config_name else model_args.model_name_or_path,
        num_labels=num_labels,
        finetuning_task=data_args.task_name,
        cache_dir=model_args.cache_dir,
        revision=model_args.model_revision,
        token=model_args.token,
        trust_remote_code=model_args.trust_remote_code,
    )

    tokenizer_name_or_path = model_args.tokenizer_name if model_args.tokenizer_name else model_args.model_name_or_path
    if config.model_type in {"bloom", "gpt2", "roberta", "deberta"}:
        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_name_or_path,
            cache_dir=model_args.cache_dir,
            use_fast=True,
            revision=model_args.model_revision,
            token=model_args.token,
            trust_remote_code=model_args.trust_remote_code,
            add_prefix_space=True,
        )
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_name_or_path,
            cache_dir=model_args.cache_dir,
            use_fast=True,
            revision=model_args.model_revision,
            token=model_args.token,
            trust_remote_code=model_args.trust_remote_code,
        )

    model = AutoModelForTokenClassification.from_pretrained(
        model_args.model_name_or_path,
        from_tf=bool(".ckpt" in model_args.model_name_or_path),
        config=config,
        cache_dir=model_args.cache_dir,
        revision=model_args.model_revision,
        token=model_args.token,
        trust_remote_code=model_args.trust_remote_code,
        ignore_mismatched_sizes=model_args.ignore_mismatched_sizes,
    )

    # Tokenizer check: this script requires a fast tokenizer.
    if not isinstance(tokenizer, PreTrainedTokenizerFast):
        raise TypeError(
            "This example script only works for models that have a fast tokenizer. Check out the big table of models at"
            " https://huggingface.co/transformers/index.html#supported-frameworks to find the model types that meet"
            " this requirement"
        )

    # Model has labels -> use them.
    if model.config.label2id != PretrainedConfig(num_labels=num_labels).label2id:
        if sorted(model.config.label2id.keys()) == sorted(label_list):
            # Reorganize `label_list` to match the ordering of the model.
            if labels_are_int:
                label_to_id = {i: int(model.config.label2id[l]) for i, l in enumerate(label_list)}
                label_list = [model.config.id2label[i] for i in range(num_labels)]
            else:
                label_list = [model.config.id2label[i] for i in range(num_labels)]
                label_to_id = {l: i for i, l in enumerate(label_list)}
        else:
            logger.warning(
                "Your model seems to have been trained with labels, but they don't match the dataset: "
                f"model labels: {sorted(model.config.label2id.keys())}, dataset labels:"
                f" {sorted(label_list)}.\nIgnoring the model labels as a result.",
            )

    # Set the correspondences label/ID inside the model config
    model.config.label2id = {l: i for i, l in enumerate(label_list)}
    model.config.id2label = dict(enumerate(label_list))

    # Map that sends B-Xxx label to its I-Xxx counterpart
    b_to_i_label = []
    for idx, label in enumerate(label_list):
        if label.startswith("B-") and label.replace("B-", "I-") in label_list:
            b_to_i_label.append(label_list.index(label.replace("B-", "I-")))
        else:
            b_to_i_label.append(idx)

    # will be filled for eval / predict
    eval_super_subgroups = None
    predict_super_subgroups = None

    # Preprocessing the dataset
    # Padding strategy
    padding = "max_length" if data_args.pad_to_max_length else False

    # Tokenize all texts and align the labels with them.
    def tokenize_and_align_labels(examples):
        tokenized_inputs = tokenizer(
            examples[text_column_name],
            padding=padding,
            truncation=True,
            max_length=data_args.max_seq_length,
            # We use this argument because the texts in our dataset are lists of words (with a label for each word).
            is_split_into_words=True,
        )
        labels = []
        for i, label in enumerate(examples[label_column_name]):
            word_ids = tokenized_inputs.word_ids(batch_index=i)
            previous_word_idx = None
            label_ids = []
            for word_idx in word_ids:
                # Special tokens have a word id that is None. We set the label to -100 so they are automatically
                # ignored in the loss function.
                if word_idx is None:
                    label_ids.append(-100)
                # We set the label for the first token of each word.
                elif word_idx != previous_word_idx:
                    label_ids.append(label_to_id[label[word_idx]])
                # For the other tokens in a word, we set the label to either the current label or -100, depending on
                # the label_all_tokens flag.
                else:
                    if data_args.label_all_tokens:
                        label_ids.append(b_to_i_label[label_to_id[label[word_idx]]])
                    else:
                        label_ids.append(-100)
                previous_word_idx = word_idx

            labels.append(label_ids)
        tokenized_inputs["labels"] = labels
        return tokenized_inputs

    if training_args.do_train:
        if "train" not in raw_datasets:
            raise ValueError("--do_train requires a train dataset")
        train_dataset = raw_datasets["train"]
        if data_args.max_train_samples is not None:
            max_train_samples = min(len(train_dataset), data_args.max_train_samples)
            train_dataset = train_dataset.select(range(max_train_samples))

        if data_args.id_column_name is None:
            raise ValueError("--id_column_name is required.")
        if data_args.id_column_name not in train_dataset.column_names:
            raise KeyError(f"id_column_name '{data_args.id_column_name}' not found in train dataset.")

        train_ids = [str(x) for x in train_dataset[data_args.id_column_name]]
        if len(train_ids) != len(set(train_ids)):
            raise ValueError("Duplicate ids in train split. Fix doc_id uniqueness first.")

        with training_args.main_process_first(desc="train dataset map pre-processing"):
            train_dataset = train_dataset.map(
                tokenize_and_align_labels,
                batched=True,
                num_proc=data_args.preprocessing_num_workers,
                load_from_cache_file=not data_args.overwrite_cache,
                desc="Running tokenizer on train dataset",
            )

    if training_args.do_eval:
        if "validation" not in raw_datasets:
            raise ValueError("--do_eval requires a validation dataset")
        eval_dataset = raw_datasets["validation"]
        if data_args.max_eval_samples is not None:
            max_eval_samples = min(len(eval_dataset), data_args.max_eval_samples)
            eval_dataset = eval_dataset.select(range(max_eval_samples))
        with training_args.main_process_first(desc="validation dataset map pre-processing"):
            eval_dataset = eval_dataset.map(
                tokenize_and_align_labels,
                batched=True,
                num_proc=data_args.preprocessing_num_workers,
                load_from_cache_file=not data_args.overwrite_cache,
                desc="Running tokenizer on validation dataset",
            )
        # Cache group labels for group-wise metrics (optional).
        if data_args.group_column_name is not None and data_args.group_column_name in eval_dataset.column_names:
            eval_super_subgroups = list(eval_dataset[data_args.group_column_name])
        else:
            if data_args.group_column_name is not None:
                logger.warning(
                    f"group_column_name={data_args.group_column_name} not in eval columns "
                    f"{eval_dataset.column_names}, skip group metrics for eval."
                )
            eval_super_subgroups = None
    else:
        eval_super_subgroups = None

    if training_args.do_predict:
        if "test" not in raw_datasets:
            raise ValueError("--do_predict requires a test dataset")
        predict_dataset = raw_datasets["test"]
        if data_args.max_predict_samples is not None:
            max_predict_samples = min(len(predict_dataset), data_args.max_predict_samples)
            predict_dataset = predict_dataset.select(range(max_predict_samples))
        with training_args.main_process_first(desc="prediction dataset map pre-processing"):
            predict_dataset = predict_dataset.map(
                tokenize_and_align_labels,
                batched=True,
                num_proc=data_args.preprocessing_num_workers,
                load_from_cache_file=not data_args.overwrite_cache,
                desc="Running tokenizer on prediction dataset",
            )
        if data_args.group_column_name is not None and data_args.group_column_name in predict_dataset.column_names:
            predict_super_subgroups = list(predict_dataset[data_args.group_column_name])
        else:
            if data_args.group_column_name is not None:
                logger.warning(
                    f"group_column_name={data_args.group_column_name} not in predict columns "
                    f"{predict_dataset.column_names}, skip group metrics for predict."
                )
            predict_super_subgroups = None
    else:
        predict_super_subgroups = None

    # Data collator
    data_collator = DataCollatorForTokenClassification(tokenizer, pad_to_multiple_of=8 if training_args.fp16 else None)

    # Metrics
    metric = evaluate.load("seqeval", cache_dir=model_args.cache_dir)

    def compute_metrics(p):
        predictions, labels = p
        if not training_args.eval_do_concat_batches:
            predictions = np.hstack(predictions)
            labels = np.hstack(labels)

        pred_ids = np.argmax(predictions, axis=2)

        true_predictions = [
            [label_list[pi] for (pi, li) in zip(pred_row, lab_row) if li != -100]
            for pred_row, lab_row in zip(pred_ids, labels)
        ]
        true_labels = [
            [label_list[li] for (pi, li) in zip(pred_row, lab_row) if li != -100]
            for pred_row, lab_row in zip(pred_ids, labels)
        ]

        def summarize(res: dict):
            overall = {
                "overall_precision": res["overall_precision"],
                "overall_recall": res["overall_recall"],
                "overall_f1": res["overall_f1"],
                "overall_accuracy": res["overall_accuracy"],
            }

            if not data_args.return_entity_level_metrics:
                return overall, None

            f1s = []
            entity_f1 = {}
            for k, v in res.items():
                if isinstance(v, dict) and "f1" in v:
                    entity_f1[k] = v["f1"]
                    f1s.append(v["f1"])

            if not f1s:
                raise ValueError("No entity-level F1 found; cannot compute macro/combined_score.")

            overall_micro_f1 = overall["overall_f1"]
            overall_macro_f1 = float(np.mean(f1s))
            overall["overall_micro_f1"] = overall_micro_f1
            overall["overall_macro_f1"] = overall_macro_f1
            overall["combined_score"] = float(np.mean([overall_micro_f1, overall_macro_f1]))
            return overall, entity_f1

        # -------- overall --------
        res_all = metric.compute(predictions=true_predictions, references=true_labels)
        overall, entity_f1 = summarize(res_all)

        # -------- detect stage + group source --------
        group_src = None
        stage = None
        if eval_super_subgroups is not None and len(eval_super_subgroups) == len(true_labels):
            group_src = eval_super_subgroups
            stage = "eval"
        elif predict_super_subgroups is not None and len(predict_super_subgroups) == len(true_labels):
            group_src = predict_super_subgroups
            stage = "predict"

        # -------- per-group metrics --------
        group_metrics = {}
        group_rows = []

        if group_src is not None:
            group_indices = defaultdict(list)
            for i, g in enumerate(group_src):
                group_indices[g].append(i)

            for g, idxs in group_indices.items():
                g_pred = [true_predictions[i] for i in idxs]
                g_lab = [true_labels[i] for i in idxs]
                g_res = metric.compute(predictions=g_pred, references=g_lab)

                g_overall, _ = summarize(g_res)

                if data_args.return_entity_level_metrics:
                    g_micro = g_overall["overall_micro_f1"]
                    g_macro = g_overall["overall_macro_f1"]
                    group_metrics[f"group_{g}_micro_f1"] = g_micro
                    group_metrics[f"group_{g}_macro_f1"] = g_macro
                    group_rows.append((g, g_micro, g_macro, len(idxs)))
                else:
                    # 保持你现有逻辑：不开 entity-level 时，输出 group overall
                    group_metrics[f"group_{g}_precision"] = g_overall["overall_precision"]
                    group_metrics[f"group_{g}_recall"] = g_overall["overall_recall"]
                    group_metrics[f"group_{g}_f1"] = g_overall["overall_f1"]
                    group_metrics[f"group_{g}_accuracy"] = g_overall["overall_accuracy"]
                    group_rows.append((g, g_overall["overall_f1"], None, len(idxs)))

        # -------- clean logging: 2 independent blocks --------
        if training_args.local_rank in (-1, 0):
            if group_rows:
                group_rows.sort(key=lambda x: x[0])
                if data_args.return_entity_level_metrics:
                    lines = ["subgroup\tmicro_f1\tmacro_f1\tn"]
                    lines += [f"{g}\t{m1:.4f}\t{m2:.4f}\t{n}" for g, m1, m2, n in group_rows]
                else:
                    lines = ["subgroup\toverall_f1\tn"]
                    lines += [f"{g}\t{m1:.4f}\t{n}" for g, m1, _, n in group_rows]
                logger.info("\n[%s] Subgroup summary\n%s", stage, "\n".join(lines))

            if entity_f1 is not None:
                ent_items = sorted(entity_f1.items(), key=lambda x: x[0])
                lines = ["entity\tf1"]
                lines += [f"{k}\t{v:.4f}" for k, v in ent_items]
                logger.info(
                    "\n[%s] Entity F1 (global)\n%s\nmicro=%.4f  macro=%.4f  combined=%.4f",
                    stage,
                    "\n".join(lines),
                    overall["overall_micro_f1"],
                    overall["overall_macro_f1"],
                    overall["combined_score"],
                )

        # -------- return minimal dict to keep Trainer output clean --------
        final_results = {
            "overall_precision": overall["overall_precision"],
            "overall_recall": overall["overall_recall"],
            "overall_f1": overall["overall_f1"],
            "overall_accuracy": overall["overall_accuracy"],
        }
        if data_args.return_entity_level_metrics:
            final_results["overall_micro_f1"] = overall["overall_micro_f1"]
            final_results["overall_macro_f1"] = overall["overall_macro_f1"]
            final_results["combined_score"] = overall["combined_score"]

        final_results.update(group_metrics)
        return final_results


    # Initialize our Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset if training_args.do_train else None,
        eval_dataset=eval_dataset if training_args.do_eval else None,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    # Training
    if training_args.do_train:
        checkpoint = None
        if training_args.resume_from_checkpoint is not None:
            checkpoint = training_args.resume_from_checkpoint
        elif last_checkpoint is not None:
            checkpoint = last_checkpoint
        train_result = trainer.train(resume_from_checkpoint=checkpoint)
        metrics = train_result.metrics
        trainer.save_model()  # Saves the tokenizer too for easy upload

        if data_args.export_predictions:
            export_dir = os.path.join(training_args.output_dir, "export")
            pred_out = trainer.predict(train_dataset)
            export_example_level_artifacts(
                export_dir=export_dir,
                ids=train_ids,
                predictions=pred_out.predictions,
                label_ids=pred_out.label_ids,
                id2label=model.config.id2label,
            )

        max_train_samples = (
            data_args.max_train_samples if data_args.max_train_samples is not None else len(train_dataset)
        )
        metrics["train_samples"] = min(max_train_samples, len(train_dataset))

        trainer.log_metrics("train", metrics)
        trainer.save_metrics("train", metrics)
        trainer.save_state()

    # Evaluation
    if training_args.do_eval:
        logger.info("*** Evaluate ***")

        metrics = trainer.evaluate()

        max_eval_samples = data_args.max_eval_samples if data_args.max_eval_samples is not None else len(eval_dataset)
        metrics["eval_samples"] = min(max_eval_samples, len(eval_dataset))

        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)

    # Predict
    if training_args.do_predict:
        logger.info("*** Predict ***")

        predictions, labels, metrics = trainer.predict(predict_dataset, metric_key_prefix="predict")
        predictions = np.argmax(predictions, axis=2)

        # Remove ignored index (special tokens)
        true_predictions = [
            [label_list[p] for (p, l) in zip(prediction, label) if l != -100]
            for prediction, label in zip(predictions, labels)
        ]

        trainer.log_metrics("predict", metrics)
        trainer.save_metrics("predict", metrics)

        # Save predictions
        output_predictions_file = os.path.join(training_args.output_dir, "predictions.txt")
        if trainer.is_world_process_zero():
            with open(output_predictions_file, "w") as writer:
                for prediction in true_predictions:
                    writer.write(" ".join(prediction) + "\n")

    kwargs = {"finetuned_from": model_args.model_name_or_path, "tasks": "token-classification"}
    if data_args.dataset_name is not None:
        kwargs["dataset_tags"] = data_args.dataset_name
        if data_args.dataset_config_name is not None:
            kwargs["dataset_args"] = data_args.dataset_config_name
            kwargs["dataset"] = f"{data_args.dataset_name} {data_args.dataset_config_name}"
        else:
            kwargs["dataset"] = data_args.dataset_name

    if training_args.push_to_hub:
        trainer.push_to_hub(**kwargs)
    else:
        trainer.create_model_card(**kwargs)


def _mp_fn(index):
    # For xla_spawn (TPUs)
    main()


if __name__ == "__main__":
    main()