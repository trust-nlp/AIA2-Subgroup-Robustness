#!/bin/bash
#SBATCH --job-name=cls_iter
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=50G
#SBATCH --time=24:00:00


# set -eo pipefail

export HF_HOME=/project/.cache/huggingface
export HF_HUB_CACHE="${HF_HOME}/hub"
export HF_DATASETS_CACHE="${HF_HOME}/datasets_${SLURM_JOB_ID}"

cleanup() {
  status=$?
  if [ "$status" -eq 0 ]; then
    rm -rf "$HF_DATASETS_CACHE"
  else
    echo "[WARN] Job failed (exit=$status); keeping HF_DATASETS_CACHE=$HF_DATASETS_CACHE for debugging."
  fi
}
trap cleanup EXIT

source /project/miniconda3/bin/activate
conda activate shift_env


# dataset_name="covid19_emergency_event_json"
# TEXT_COLUMN="text"
# LABEL_COLUMN="all_events"
# SUBGROUP_COLUMN="country"

# dataset_name="Social-Chem-101_json"
# TEXT_COLUMN="input"
# LABEL_COLUMN="label"
# SUBGROUP_COLUMN="area"

# dataset_name="HateXplain"
# TEXT_COLUMN="text"
# LABEL_COLUMN="label"
# SUBGROUP_COLUMN="target"

# dataset_name="HumAID_events_agg"
# TEXT_COLUMN="tweet_text"
# LABEL_COLUMN="class_label"
# SUBGROUP_COLUMN="source"

# dataset_name="scicite_clean"
# TEXT_COLUMN="text"
# LABEL_COLUMN="label"
# SUBGROUP_COLUMN="source"

# dataset_name="WWW2015_US/raw/splits_10pct_811"

dataset_name="WWW2015_US"
TEXT_COLUMN="text"
LABEL_COLUMN="rating"
SUBGROUP_COLUMN="company_id"

ID_COLUMN="id"

dataset_json_dir="/CLS_Data/${dataset_name}"

log_base_dir="/CLS_Method/log_phi-4"
mkdir -p "$log_base_dir"
log_file="${log_base_dir}/${dataset_name}_${SLURM_JOB_ID}.log"
exec > >(tee -a "$log_file") 2>&1

# ${dataset_name}_

# CLS_MODEL="answerdotai/ModernBERT-base"
CLS_MODEL="microsoft/deberta-v3-base"
EMBEDDING_MODEL="/project/imbalance/models/bge-large-en-v1.5"
# LLM_MODEL="Qwen/Qwen3-32B"
# LLM_MODEL="Qwen/Qwen3-14B"
LLM_MODEL="microsoft/phi-4"
# LLM_FAMILY: auto | qwen | phi
LLM_FAMILY="phi"


train_file="${dataset_json_dir}/train.json"
validation_file="${dataset_json_dir}/validation.json"
test_file="${dataset_json_dir}/test.json"


run_tag="${SLURM_JOB_ID}"
output_root="/CLS_Method/out/${dataset_name}/run_${run_tag}"
analysis_dir="${output_root}/analysis"
final_dir="${output_root}/final"

mkdir -p "$output_root" "$analysis_dir" "$final_dir"


ROUNDS=8
EPOCHS_PER_ROUND=1
WARMUP_ROUNDS=1

THRESHOLD=0.1
MOVE_FRAC=0.2
MAX_AUG=80
MIN_SLICE_SIZE=100
SIZE_EXP=0.8
SLICE_ALPHA=0.1

AUG_PER_SEED=2


if [ "${WARMUP_ROUNDS}" -ge "${ROUNDS}" ]; then
  echo "ERROR: WARMUP_ROUNDS must be < ROUNDS"
  exit 1
fi

current_train="${train_file}"

best_score="-1.0"
best_round="-1"
best_model=""
best_train=""

update_best() {
  local round_dir="$1"
  local r="$2"
  local train_used="$3"
  local score

  if [ ! -f "${round_dir}/eval_results.json" ]; then
    echo "ERROR: missing ${round_dir}/eval_results.json"
    exit 1
  fi

  score=$(python - <<PY
import json
with open("${round_dir}/eval_results.json","r") as f:
    d=json.load(f)
print(float(d["eval_combined_score"]))
PY
)

  if python - <<PY
b=float("${best_score}")
m=float("${score}")
raise SystemExit(0 if m>b else 1)
PY
  then
    best_score="${score}"
    best_round="${r}"
    best_model="${round_dir}"
    best_train="${train_used}"
    echo "[BEST] round=${best_round} eval_combined_score=${best_score} model=${best_model} train=${best_train}"
  fi
}

# Warmup: train + val only (no test, no aug)
for r in $(seq 1 ${WARMUP_ROUNDS}); do
  round_dir="${output_root}/round_${r}"
  mkdir -p "${round_dir}"

  if [ "${r}" -eq 1 ]; then
    init_model="${CLS_MODEL}"
  else
    init_model="${output_root}/round_$((r-1))"
  fi

  echo ">>> Warmup Round ${r}: ERM train (${EPOCHS_PER_ROUND} epoch)"
  python /CLS_Method/train_cls.py \
    --model_name_or_path "${init_model}" \
    --train_file "${current_train}" \
    --validation_file "${validation_file}" \
    --text_column_names "${TEXT_COLUMN}" \
    --label_column_name "${LABEL_COLUMN}" \
    --id_column_name "${ID_COLUMN}" \
    --subgroup_column_name "${SUBGROUP_COLUMN}" \
    --metric_name f1 \
    --do_train --do_eval \
    --max_seq_length 512 \
    --per_device_train_batch_size 16 \
    --per_device_eval_batch_size 16 \
    --learning_rate 2e-5 \
    --num_train_epochs "${EPOCHS_PER_ROUND}" \
    --output_dir "${round_dir}" \
    --overwrite_output_dir \
    --cache_dir "${HF_HOME}" \
    --save_strategy no \
    --seed 42

  update_best "${round_dir}" "${r}" "${current_train}"
done

# Main: train + export every round; augment only if r < ROUNDS
for r in $(seq $((WARMUP_ROUNDS+1)) ${ROUNDS}); do
  round_dir="${output_root}/round_${r}"
  round_analysis="${analysis_dir}/round_${r}"
  next_train="${output_root}/train_round_${r}.json"

  mkdir -p "${round_dir}" "${round_analysis}"

  init_model="${output_root}/round_$((r-1))"

  echo ">>> Round ${r}: ERM train (${EPOCHS_PER_ROUND} epoch) + export"
  python /CLS_Method/train_cls.py \
    --model_name_or_path "${init_model}" \
    --train_file "${current_train}" \
    --validation_file "${validation_file}" \
    --text_column_names "${TEXT_COLUMN}" \
    --label_column_name "${LABEL_COLUMN}" \
    --id_column_name "${ID_COLUMN}" \
    --subgroup_column_name "${SUBGROUP_COLUMN}" \
    --metric_name f1 \
    --do_train --do_eval \
    --max_seq_length 512 \
    --per_device_train_batch_size 16 \
    --per_device_eval_batch_size 16 \
    --learning_rate 2e-5 \
    --num_train_epochs "${EPOCHS_PER_ROUND}" \
    --output_dir "${round_dir}" \
    --overwrite_output_dir \
    --cache_dir "${HF_HOME}" \
    --export_embeddings_predictions \
    --save_strategy no \
    --seed 42

  update_best "${round_dir}" "${r}" "${current_train}"

  if [ "${r}" -lt "${ROUNDS}" ]; then
    echo ">>> Round ${r}: Re-slicing (BGE + Leiden)"

    rm -f "${round_analysis}/bge_embeddings.npy" \
      "${round_analysis}/bge_embeddings.npy.ids.npy"

    python /CLS_Method/slicing.py \
      --train_file "${current_train}" \
      --export_dir "${round_dir}/export" \
      --output_dir "${round_analysis}" \
      --embedding_model_path "${EMBEDDING_MODEL}" \
      --text_column "${TEXT_COLUMN}" \
      --id_column "${ID_COLUMN}" \
      --n_neighbors 15 \
      --resolution 1.0 \
      --alpha "${SLICE_ALPHA}"

    export EXPORT_DIR="${round_dir}/export"
    export SLICING_DIR="${round_analysis}"
    echo ">>> Round ${r}: Sanity check slicing cache vs export ids"
    python - <<'PY'
import numpy as np, os
export_dir = os.environ["EXPORT_DIR"]
slicing_dir = os.environ["SLICING_DIR"]
ids1 = np.load(os.path.join(export_dir, "ids.npy"), allow_pickle=True)
ids2 = np.load(os.path.join(slicing_dir, "bge_embeddings.npy.ids.npy"), allow_pickle=True)
if ids1.shape != ids2.shape or not (ids1 == ids2).all():
    raise ValueError("bge_embeddings.npy.ids.npy must exactly match export/ids.npy")
emb = np.load(os.path.join(slicing_dir, "bge_embeddings.npy"))
if emb.shape[0] != ids1.shape[0]:
    raise ValueError("bge_embeddings.npy row count must match ids.npy length")
print("[OK] slicing cache aligned")
PY

    echo ">>> Round ${r}: Gap plan (hard examples, exclude augmented)"
    python /CLS_Method/gap_gen.py \
      --train_file "${current_train}" \
      --id_column "${ID_COLUMN}" \
      --export_dir "${round_dir}/export" \
      --slicing_dir "${round_analysis}" \
      --output_dir "${round_analysis}" \
      --threshold "${THRESHOLD}" \
      --move_frac "${MOVE_FRAC}" \
      --max_augment "${MAX_AUG}" \
      --min_slice_size "${MIN_SLICE_SIZE}" \
      --size_exp "${SIZE_EXP}" \
      --aug_per_seed "${AUG_PER_SEED}"

    echo ">>> Round ${r}: LLM augmentation"
    python /CLS_Method/augment.py \
      --train_file "${current_train}" \
      --plan_file "${round_analysis}/augmentation_plan.json" \
      --output_file "${next_train}" \
      --model_path "${LLM_MODEL}" \
      --llm_family "${LLM_FAMILY}" \
      --export_dir "${round_dir}/export" \
      --embedding_model_path "${EMBEDDING_MODEL}" \
      --cls_model_path "${round_dir}" \
      --text_column "${TEXT_COLUMN}" \
      --id_column "${ID_COLUMN}" \
      --label_field "${LABEL_COLUMN}" \
      --num_candidates 20 \
      --max_chars_cap 280 \
      --ref_k 5 \
      --max_new_tokens 280 \
      --temperature 0.85 \
      --top_p 0.90 \
      --w_pred_sim 1.0 \
      --w_sem_div 1.0

    current_train="${next_train}"
  fi
done

# qwen3-14B Settings:
    # temperature=0.7,
    # top_p=0.8,
    # top_k=20,
# qwen3-32B Settings:
    # --temperature 0.85 \
    # --top_p 0.95 \

# Test once (final model only)
if [ -z "${best_model}" ] || [ -z "${best_train}" ]; then
  echo "ERROR: best_model/best_train empty; did --do_eval run and produce eval_results.json?"
  exit 1
fi
final_model="${best_model}"
echo ">>> Final: test once with best round=${best_round} score=${best_score}"

cat > "${final_dir}/best.txt" <<EOF
best_round=${best_round}
best_score=${best_score}
best_model=${best_model}
best_train=${best_train}
EOF

python /CLS_Method/train_cls.py \
  --model_name_or_path "${final_model}" \
  --train_file "${best_train}" \
  --validation_file "${validation_file}" \
  --test_file "${test_file}" \
  --text_column_names "${TEXT_COLUMN}" \
  --label_column_name "${LABEL_COLUMN}" \
  --id_column_name "${ID_COLUMN}" \
  --subgroup_column_name "${SUBGROUP_COLUMN}" \
  --metric_name f1 \
  --do_predict \
  --max_seq_length 512 \
  --per_device_eval_batch_size 16 \
  --num_train_epochs 0 \
  --output_dir "${final_dir}" \
  --overwrite_output_dir \
  --cache_dir "${HF_HOME}"

# sbatch CLS_Method/run_cls.sh

