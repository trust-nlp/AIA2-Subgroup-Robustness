# CLS_Method/train_cls.py
import logging
import os
import random
import sys
from dataclasses import dataclass, field
from typing import Any, Optional

import datasets
import evaluate
import numpy as np
from sklearn.metrics import f1_score
from datasets import Value, Sequence, load_dataset

import transformers
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EvalPrediction,
    HfArgumentParser,
    Trainer,
    TrainingArguments,
    default_data_collator,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint
from transformers.utils.versions import require_version


require_version("datasets>=1.8.0", "To fix: pip install -r examples/pytorch/text-classification/requirements.txt")


logger = logging.getLogger(__name__)

@dataclass
class DataTrainingArguments:
    """
    Arguments pertaining to what data we are going to input our model for training and eval.

    Using `HfArgumentParser` we can turn this class
    into argparse arguments to be able to specify them on
    the command line.
    """

    dataset_name: Optional[str] = field(
        default=None, metadata={"help": "The name of the dataset to use (via the datasets library)."}
    )
    dataset_config_name: Optional[str] = field(
        default=None, metadata={"help": "The configuration name of the dataset to use (via the datasets library)."}
    )
    do_regression: bool = field(
        default=None,
        metadata={
            "help": "Whether to do regression instead of classification. If None, will be inferred from the dataset."
        },
    )
    text_column_names: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "The name of the text column in the input dataset or a CSV/JSON file. "
                'If not specified, will use the "sentence" column for single/multi-label classification task.'
            )
        },
    )
    text_column_delimiter: Optional[str] = field(
        default=" ", metadata={"help": "The delimiter to use to join text columns into a single sentence."}
    )
    train_split_name: Optional[str] = field(
        default=None,
        metadata={
            "help": 'The name of the train split in the input dataset. If not specified, will use the "train" split when do_train is enabled'
        },
    )
    validation_split_name: Optional[str] = field(
        default=None,
        metadata={
            "help": 'The name of the validation split in the input dataset. If not specified, will use the "validation" split when do_eval is enabled'
        },
    )
    test_split_name: Optional[str] = field(
        default=None,
        metadata={
            "help": 'The name of the test split in the input dataset. If not specified, will use the "test" split when do_predict is enabled'
        },
    )
    remove_splits: Optional[str] = field(
        default=None,
        metadata={"help": "The splits to remove from the dataset. Multiple splits should be separated by commas."},
    )
    remove_columns: Optional[str] = field(
        default=None,
        metadata={"help": "The columns to remove from the dataset. Multiple columns should be separated by commas."},
    )
    label_column_name: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "The name of the label column in the input dataset or a CSV/JSON file. "
                'If not specified, will use the "label" column for single/multi-label classification task'
            )
        },
    )
    id_column_name: Optional[str] = field(
        default="id",
        metadata={"help": "Name of the unique ID column used for alignment when exporting predictions."},
    )
    subgroup_column_name: Optional[str] = field(
        default=None,
        metadata={"help": "Name of subgroup column for per-subgroup metrics (e.g., 'area')."},
    )
    max_seq_length: int = field(
        default=128,
        metadata={
            "help": (
                "The maximum total input sequence length after tokenization. Sequences longer "
                "than this will be truncated, sequences shorter will be padded."
            )
        },
    )
    preprocessing_num_workers: Optional[int] = field(
        default=None,
        metadata={"help": "The number of processes to use for the preprocessing."},
    )
    overwrite_cache: bool = field(
        default=False, metadata={"help": "Overwrite the cached preprocessed datasets or not."}
    )
    pad_to_max_length: bool = field(
        default=True,
        metadata={
            "help": (
                "Whether to pad all samples to `max_seq_length`. "
                "If False, will pad the samples dynamically when batching to the maximum length in the batch."
            )
        },
    )
    shuffle_train_dataset: bool = field(
        default=False, metadata={"help": "Whether to shuffle the train dataset or not."}
    )
    shuffle_seed: int = field(
        default=42, metadata={"help": "Random seed that will be used to shuffle the train dataset."}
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
    metric_name: Optional[str] = field(default=None, metadata={"help": "The metric to use for evaluation."})
    train_file: Optional[str] = field(
        default=None, metadata={"help": "A csv or a json file containing the training data."}
    )
    validation_file: Optional[str] = field(
        default=None, metadata={"help": "A csv or a json file containing the validation data."}
    )
    test_file: Optional[str] = field(default=None, metadata={"help": "A csv or a json file containing the test data."})

    # === Export controls ===
    export_embeddings_predictions: bool = field(
        default=False, metadata={"help": "Export z, logits, y for train split."}
    )
    def __post_init__(self):
        if self.dataset_name is None:
            if self.train_file is None or self.validation_file is None:
                raise ValueError(" training/validation file or a dataset name.")

            train_extension = self.train_file.split(".")[-1]
            assert train_extension in ["csv", "json"], "`train_file` should be a csv or a json file."
            validation_extension = self.validation_file.split(".")[-1]
            assert validation_extension == train_extension, (
                "`validation_file` should have the same extension (csv or json) as `train_file`."
            )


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
    use_fast_tokenizer: bool = field(
        default=True,
        metadata={"help": "Whether to use one of the fast tokenizer (backed by the tokenizers library) or not."},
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


def get_label_list(raw_dataset, split="train") -> list[str]:
    """Get the list of labels from a multi-label dataset"""

    if isinstance(raw_dataset[split]["label"][0], list):
        label_list = [label for sample in raw_dataset[split]["label"] for label in sample]
        label_list = list(set(label_list))
    else:
        label_list = raw_dataset[split].unique("label")
    # we will treat the label list as a list of string instead of int, consistent with model.config.label2id
    label_list = [str(label) for label in label_list]
    return label_list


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
    # send_example_telemetry("run_classification", model_args, data_args)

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

    # Get the datasets: you can either provide your own CSV/JSON training and evaluation files, or specify a dataset name
    # to load from huggingface/datasets. In ether case, you can specify a the key of the column(s) containing the text and
    # the key of the column containing the label. If multiple columns are specified for the text, they will be joined together
    # for the actual text value.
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
        # Try print some info about the dataset
        logger.info(f"Dataset loaded: {raw_datasets}")
        logger.info(raw_datasets)
    else:
        # Loading a dataset from your local files.
        # CSV/JSON training and evaluation files are needed.
        data_files = {"train": data_args.train_file, "validation": data_args.validation_file}

        # Get the test dataset: you can provide your own CSV/JSON test file
        if training_args.do_predict:
            if data_args.test_file is not None:
                train_extension = data_args.train_file.split(".")[-1]
                test_extension = data_args.test_file.split(".")[-1]
                assert test_extension == train_extension, (
                    "`test_file` should have the same extension (csv or json) as `train_file`."
                )
                data_files["test"] = data_args.test_file
            else:
                raise ValueError("Need either a dataset name or a test file for `do_predict`.")

        for key in data_files:
            logger.info(f"load a local file for {key}: {data_files[key]}")

        if data_args.train_file.endswith(".csv"):
            # Loading a dataset from local csv files
            raw_datasets = load_dataset(
                "csv",
                data_files=data_files,
                cache_dir=model_args.cache_dir,
                token=model_args.token,
            )
        else:
            # Loading a dataset from local json files
            raw_datasets = load_dataset(
                "json",
                data_files=data_files,
                cache_dir=model_args.cache_dir,
                token=model_args.token,
            )

    # See more about loading any type of standard or custom dataset at
    # https://huggingface.co/docs/datasets/loading_datasets.

    if data_args.remove_splits is not None:
        for split in data_args.remove_splits.split(","):
            logger.info(f"removing split {split}")
            raw_datasets.pop(split)

    if data_args.train_split_name is not None:
        logger.info(f"using {data_args.train_split_name} as train set")
        raw_datasets["train"] = raw_datasets[data_args.train_split_name]
        raw_datasets.pop(data_args.train_split_name)

    if data_args.validation_split_name is not None:
        logger.info(f"using {data_args.validation_split_name} as validation set")
        raw_datasets["validation"] = raw_datasets[data_args.validation_split_name]
        raw_datasets.pop(data_args.validation_split_name)

    if data_args.test_split_name is not None:
        logger.info(f"using {data_args.test_split_name} as test set")
        raw_datasets["test"] = raw_datasets[data_args.test_split_name]
        raw_datasets.pop(data_args.test_split_name)

    if data_args.remove_columns is not None:
        for split in raw_datasets:
            for column in data_args.remove_columns.split(","):
                logger.info(f"removing column {column} from split {split}")
                raw_datasets[split] = raw_datasets[split].remove_columns(column)

    if data_args.label_column_name is not None and data_args.label_column_name != "label":
        for key in raw_datasets:
            raw_datasets[key] = raw_datasets[key].rename_column(data_args.label_column_name, "label")

    # === Task type detection: strict, no dtype on list/sequence ===
    label_feature = raw_datasets["train"].features["label"]

    if data_args.do_regression is not None:
        is_regression = data_args.do_regression
    else:
        is_regression = isinstance(label_feature, Value) and label_feature.dtype in ("float32", "float64")

    is_multi_label = isinstance(label_feature, Sequence)

    if is_regression:
        # Regression: single float target, force float32
        label_list = None
        num_labels = 1
        for split in raw_datasets:
            try:
                raw_datasets[split] = raw_datasets[split].cast_column("label", Value("float32"))
            except Exception as e:
                raise TypeError(f"Failed to cast {split}.label to float32: {e}")
    else:
        # Classification (single-label or multi-label)
        if is_multi_label:
            logger.info("Label column is a Sequence -> multi-label classification.")
        # Build union label set across splits
        label_list = get_label_list(raw_datasets, split="train")
        for split in ["validation", "test"]:
            if split in raw_datasets:
                diff = set(get_label_list(raw_datasets, split=split)).difference(set(label_list))
                if diff:
                    logger.warning(f"Labels {diff} in {split} but not in train; adding to label list.")
                    label_list += list(diff)

        

        label_list.sort()
        num_labels = len(label_list)
        if num_labels <= 1:
            raise ValueError("You need more than one label to do classification.")

    # Load pretrained model and tokenizer
    # In distributed training, the .from_pretrained methods guarantee that only one local process can concurrently
    # download model & vocab.
    config = AutoConfig.from_pretrained(
        model_args.config_name if model_args.config_name else model_args.model_name_or_path,
        num_labels=num_labels,
        finetuning_task="text-classification",
        cache_dir=model_args.cache_dir,
        revision=model_args.model_revision,
        token=model_args.token,
        trust_remote_code=model_args.trust_remote_code,
    )

    if is_regression:
        config.problem_type = "regression"
        logger.info("setting problem type to regression")
    elif is_multi_label:
        config.problem_type = "multi_label_classification"
        logger.info("setting problem type to multi label classification")
    else:
        config.problem_type = "single_label_classification"
        logger.info("setting problem type to single label classification")

    tokenizer = AutoTokenizer.from_pretrained(
        model_args.tokenizer_name if model_args.tokenizer_name else model_args.model_name_or_path,
        cache_dir=model_args.cache_dir,
        use_fast=model_args.use_fast_tokenizer,
        revision=model_args.model_revision,
        token=model_args.token,
        trust_remote_code=model_args.trust_remote_code,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        model_args.model_name_or_path,
        from_tf=bool(".ckpt" in model_args.model_name_or_path),
        config=config,
        cache_dir=model_args.cache_dir,
        revision=model_args.model_revision,
        token=model_args.token,
        trust_remote_code=model_args.trust_remote_code,
        ignore_mismatched_sizes=model_args.ignore_mismatched_sizes,
    )

    # Padding strategy
    if data_args.pad_to_max_length:
        padding = "max_length"
    else:
        # We will pad later, dynamically at batch creation, to the max sequence length in each batch
        padding = False

    # for training ,we will update the config with label infos,
    # if do_train is not set, we will use the label infos in the config
    if training_args.do_train and not is_regression:  # classification, training
        label_to_id = {v: i for i, v in enumerate(label_list)}
        # update config with label infos
        if model.config.label2id != label_to_id:
            logger.warning(
                "The label2id key in the model config.json is not equal to the label2id key of this "
                "run. You can ignore this if you are doing finetuning."
            )
        model.config.label2id = label_to_id
        model.config.id2label = {id: label for label, id in label_to_id.items()}
    elif not is_regression:  # classification, but not training
        logger.info("using label infos in the model config")
        logger.info(f"label2id: {model.config.label2id}")
        label_to_id = model.config.label2id
    else:  # regression
        label_to_id = None

    if data_args.max_seq_length > tokenizer.model_max_length:
        logger.warning(
            f"The max_seq_length passed ({data_args.max_seq_length}) is larger than the maximum length for the "
            f"model ({tokenizer.model_max_length}). Using max_seq_length={tokenizer.model_max_length}."
        )
    max_seq_length = min(data_args.max_seq_length, tokenizer.model_max_length)

    def multi_labels_to_ids(labels: list[str]) -> list[float]:
        ids = [0.0] * len(label_to_id)  # BCELoss requires float as target type
        for label in labels:
            ids[label_to_id[label]] = 1.0
        return ids

    def preprocess_function(examples):
        if data_args.text_column_names is not None:
            text_column_names = data_args.text_column_names.split(",")
            # join together text columns into "sentence" column
            examples["sentence"] = examples[text_column_names[0]]
            for column in text_column_names[1:]:
                for i in range(len(examples[column])):
                    examples["sentence"][i] += data_args.text_column_delimiter + examples[column][i]
        # Tokenize the texts
        result = tokenizer(examples["sentence"], padding=padding, max_length=max_seq_length, truncation=True)
        if label_to_id is not None and "label" in examples:
            if is_multi_label:
                result["label"] = [multi_labels_to_ids(l) for l in examples["label"]]
            else:
                result["label"] = [label_to_id[str(l)] for l in examples["label"]]
        return result

    # Cache subgroup values before tokenization mapping
    def parse_subgroups(value: Any) -> list[str]:
        # Split strings like "A|B|C" into atomic subgroup identifiers
        return [x.strip() for x in str(value).split("|") if x.strip()]

    subgroup_values = {}
    if data_args.subgroup_column_name is not None:
        col = data_args.subgroup_column_name
        for split in list(raw_datasets.keys()):
            if col in raw_datasets[split].column_names:
                raw_vals = list(raw_datasets[split][col])
                subgroup_values[split] = [parse_subgroups(v) for v in raw_vals]
            else:
                logger.warning(f"Subgroup column '{col}' not found in split '{split}'.")

    # Running the preprocessing pipeline on all the datasets
    with training_args.main_process_first(desc="dataset map pre-processing"):
        raw_datasets = raw_datasets.map(
            preprocess_function,
            batched=True,
            num_proc=data_args.preprocessing_num_workers,
            load_from_cache_file=not data_args.overwrite_cache,
            desc="Running tokenizer on dataset",
        )

    if training_args.do_train:
        if "train" not in raw_datasets:
            raise ValueError("--do_train requires a train dataset.")
        train_dataset = raw_datasets["train"]
        if data_args.shuffle_train_dataset:
            logger.info("Shuffling the training dataset")
            train_dataset = train_dataset.shuffle(seed=data_args.shuffle_seed)
        if data_args.max_train_samples is not None:
            max_train_samples = min(len(train_dataset), data_args.max_train_samples)
            train_dataset = train_dataset.select(range(max_train_samples))

    if training_args.do_eval:
        if "validation" not in raw_datasets and "validation_matched" not in raw_datasets:
            if "test" not in raw_datasets and "test_matched" not in raw_datasets:
                raise ValueError("--do_eval requires a validation or test dataset if validation is not defined.")
            logger.warning("Validation dataset not found. Falling back to test dataset for validation.")
            eval_dataset = raw_datasets["test"]
            eval_split_for_metrics = "test"
        else:
            eval_dataset = raw_datasets["validation"]
            eval_split_for_metrics = "validation"

        if data_args.max_eval_samples is not None:
            max_eval_samples = min(len(eval_dataset), data_args.max_eval_samples)
            eval_dataset = eval_dataset.select(range(max_eval_samples))

    if training_args.do_predict or data_args.test_file is not None:
        if "test" not in raw_datasets:
            raise ValueError("--do_predict requires a test dataset")
        predict_dataset = raw_datasets["test"]
        if data_args.max_predict_samples is not None:
            max_predict_samples = min(len(predict_dataset), data_args.max_predict_samples)
            predict_dataset = predict_dataset.select(range(max_predict_samples))

    # Log a few random samples from the training set:
    if training_args.do_train:
        for index in random.sample(range(len(train_dataset)), 3):
            logger.info(f"Sample {index} of the training set: {train_dataset[index]}.")

    metric = None
    if is_regression:
        metric = evaluate.load("mse", cache_dir=model_args.cache_dir)

    def build_fixed_labels_from_labels(labels: np.ndarray) -> list[int]:
        if is_multi_label:
            y = np.asarray(labels, dtype=np.int64)
            return np.where(y.sum(axis=0) > 0)[0].astype(int).tolist()
        y = np.asarray(labels, dtype=np.int64)
        out = np.unique(y).astype(int).tolist()
        out.sort()
        return out

    def compute_metrics(p: EvalPrediction):
        preds = p.predictions[0] if isinstance(p.predictions, tuple) else p.predictions
        if is_regression:
            preds = np.squeeze(preds)
            result = metric.compute(predictions=preds, references=p.label_ids)
            if len(result) > 1:
                result["combined_score"] = np.mean(list(result.values())).item()
            return result

        fixed_labels = build_fixed_labels_from_labels(p.label_ids)
        scores = classification_scores(preds, p.label_ids, is_multi_label, fixed_labels)
        result = {"f1_macro": scores["f1_macro"], "f1_micro": scores["f1_micro"]}
        result["combined_score"] = float(np.mean([result["f1_macro"], result["f1_micro"]]))
        return result

    def classification_scores(
        preds: np.ndarray,
        labels: np.ndarray,
        is_multi_label_task: bool,
        fixed_labels: list[int] | None,
    ):
        if is_multi_label_task:
            preds_bin = (preds > 0).astype(np.int64)
            true_bin = np.asarray(labels, dtype=np.int64)

            use_idx = fixed_labels
            if use_idx is None:
                use_idx = np.where(true_bin.sum(axis=0) > 0)[0].astype(int).tolist()

            y_true = true_bin[:, use_idx]
            y_pred = preds_bin[:, use_idx]
            macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
            micro = f1_score(y_true, y_pred, average="micro", zero_division=0)
            return {"f1_macro": macro, "f1_micro": micro, "preds_bin": preds_bin}

        pred_ids = np.argmax(preds, axis=1).astype(np.int64)
        true_ids = np.asarray(labels, dtype=np.int64)

        use_ids = fixed_labels
        if use_ids is None:
            use_ids = np.unique(true_ids).astype(int).tolist()
            use_ids.sort()

        macro = f1_score(true_ids, pred_ids, labels=use_ids, average="macro", zero_division=0)
        micro = f1_score(true_ids, pred_ids, labels=use_ids, average="micro", zero_division=0)
        return {"f1_macro": macro, "f1_micro": micro, "pred_ids": pred_ids}

    def add_overall_and_subgroup_metrics(prefix: str, split_name: str, preds: np.ndarray, labels: np.ndarray, base_metrics: dict):
        out = dict(base_metrics) if base_metrics is not None else {}
        fixed_labels_split = build_fixed_labels_from_labels(labels)
        scores = classification_scores(preds, labels, is_multi_label, fixed_labels_split)
        out[f"{prefix}_f1_macro"] = scores["f1_macro"]
        out[f"{prefix}_f1_micro"] = scores["f1_micro"]
        logger.info(f"{prefix} F1 macro: {scores['f1_macro']:.6f} | micro: {scores['f1_micro']:.6f}")

        col = data_args.subgroup_column_name
        if col is not None and split_name in subgroup_values and len(subgroup_values[split_name]) == len(labels):
            memberships = subgroup_values[split_name]
            unique_groups = sorted({g for ms in memberships for g in ms})
            for g in unique_groups:
                idx = np.array([i for i, ms in enumerate(memberships) if g in ms], dtype=int)
                if idx.size == 0:
                    continue
                preds_g = preds[idx]
                labels_g = labels[idx]
                sc_g = classification_scores(preds_g, labels_g, is_multi_label, fixed_labels_split)
                key_macro = f"{prefix}_f1_macro_{col}__{g}"
                key_micro = f"{prefix}_f1_micro_{col}__{g}"
                out[key_macro] = sc_g["f1_macro"]
                out[key_micro] = sc_g["f1_micro"]
                logger.info(
                    f"{prefix} [{col}={g}] n={idx.size} F1 macro: {sc_g['f1_macro']:.6f} | micro: {sc_g['f1_micro']:.6f}"
                )
        return out


    if data_args.pad_to_max_length:
        data_collator = default_data_collator
    elif training_args.fp16:
        data_collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)
    else:
        data_collator = DataCollatorWithPadding(tokenizer)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset if training_args.do_train else None,
        eval_dataset=eval_dataset if training_args.do_eval else None,
        compute_metrics=compute_metrics,
        processing_class=tokenizer,
        data_collator=data_collator,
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
        max_train_samples = (
            data_args.max_train_samples if data_args.max_train_samples is not None else len(train_dataset)
        )
        metrics["train_samples"] = min(max_train_samples, len(train_dataset))
        trainer.save_model()  # Saves the tokenizer too for easy upload
        trainer.log_metrics("train", metrics)
        trainer.save_metrics("train", metrics)
        trainer.save_state()

    # 导出阶段：保存 logits / y / ids（仅 train split，放在训练完成之后）
    if training_args.do_train and data_args.export_embeddings_predictions:
        export_dir = os.path.join(training_args.output_dir, "export")
        os.makedirs(export_dir, exist_ok=True)

        logger.info("Exporting logits, labels, and IDs for downstream slicing.")
        # 1) 导出 logits（使用 trainer.predict 保持与评估一致的前向）
        export_output = trainer.predict(train_dataset, metric_key_prefix="export")
        logits = export_output.predictions[0] if isinstance(export_output.predictions, tuple) else export_output.predictions

        if "label" not in train_dataset.column_names:
            raise ValueError("train_dataset 缺少 label 列，无法导出 y.npy")
        y = np.array(train_dataset["label"])

        id_column = data_args.id_column_name
        if id_column is None:
            logger.warning("id_column_name 未指定，使用索引作为样本 ID。")
            ids = np.arange(len(train_dataset))
        elif id_column in train_dataset.column_names:
            ids = np.array(train_dataset[id_column])
        else:
            logger.warning(
                "ID column '%s' not found in dataset; falling back to positional indices. "
                "Downstream alignment may be unreliable.",
                id_column,
            )
            ids = np.arange(len(train_dataset))

        if trainer.is_world_process_zero():
            np.save(os.path.join(export_dir, "logits.npy"), logits)
            np.save(os.path.join(export_dir, "y.npy"), y)
            np.save(os.path.join(export_dir, "ids.npy"), ids)

    # Evaluation
    if training_args.do_eval:
        logger.info("*** Evaluate ***")
        eval_output = trainer.predict(eval_dataset, metric_key_prefix="eval")
        preds_eval = eval_output.predictions[0] if isinstance(eval_output.predictions, tuple) else eval_output.predictions
        labels_eval = eval_output.label_ids
        metrics = eval_output.metrics or {}
        max_eval_samples = data_args.max_eval_samples if data_args.max_eval_samples is not None else len(eval_dataset)
        metrics["eval_samples"] = min(max_eval_samples, len(eval_dataset))
        metrics = add_overall_and_subgroup_metrics("eval", eval_split_for_metrics, preds_eval, labels_eval, metrics)
        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)

    if training_args.do_predict:
        logger.info("*** Predict ***")
        # 要求 test 集必须带 label，否则直接报错（我们需要计算 test 指标）
        if "label" not in predict_dataset.features:
            raise ValueError("Test dataset must contain 'label' to compute test metrics, but 'label' is missing.")

        # 执行预测（保留 label，compute_metrics 会被调用）
        predict_output = trainer.predict(predict_dataset, metric_key_prefix="predict")
        preds = predict_output.predictions
        metrics = predict_output.metrics or {}

        # 记录与保存 test 指标（追加整体与分 subgroup 的 macro/micro F1）
        preds_arr = preds[0] if isinstance(preds, tuple) else preds
        labels_arr = predict_output.label_ids
        metrics = add_overall_and_subgroup_metrics("predict", "test", preds_arr, labels_arr, metrics)
        trainer.log_metrics("predict", metrics)
        trainer.save_metrics("predict", metrics)

        # 转换并保存逐条预测
        if is_regression:
            preds_to_write = np.squeeze(preds_arr)
        elif is_multi_label:
            # logits>0 等价于 sigmoid(logits)>0.5
            preds_bin = (preds_arr > 0).astype(np.int64)
            preds_to_write = [[label_list[i] for i in range(len(row)) if row[i] == 1] for row in preds_bin]
        else:
            preds_to_write = np.argmax(preds_arr, axis=1)

        output_predict_file = os.path.join(training_args.output_dir, "predict_results.txt")
        if trainer.is_world_process_zero():
            with open(output_predict_file, "w") as writer:
                logger.info("***** Predict results *****")
                writer.write("index\tprediction\n")
                for index, item in enumerate(preds_to_write):
                    if is_regression:
                        writer.write(f"{index}\t{item:3.3f}\n")
                    elif is_multi_label:
                        writer.write(f"{index}\t{item}\n")
                    else:
                        writer.write(f"{index}\t{label_list[item]}\n")
        logger.info(f"Predict predictions saved at {output_predict_file}")
    kwargs = {"finetuned_from": model_args.model_name_or_path, "tasks": "text-classification"}

    if training_args.push_to_hub:
        trainer.push_to_hub(**kwargs)
    else:
        trainer.create_model_card(**kwargs)


def _mp_fn(index):
    # For xla_spawn (TPUs)
    main()


if __name__ == "__main__":
    main()
