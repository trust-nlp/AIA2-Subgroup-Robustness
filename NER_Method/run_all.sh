#!/bin/bash
#SBATCH --job-name=ner_pipe8
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=50G
#SBATCH --time=12:00:00


set -eo pipefail
shopt -s nullglob

source /project/miniconda3/bin/activate
conda activate shift_env
nvidia-smi

umask 002

export HF_HOME=/project/.cache/huggingface
export HF_HUB_CACHE="${HF_HOME}/hub"
export HF_DATASETS_CACHE="${HF_HOME}/datasets_${SLURM_JOB_ID}"

cleanup() {
  status=$?
  if [ "${status}" -eq 0 ]; then
    rm -rf "${HF_DATASETS_CACHE}"
  else
    echo "[WARN] Job failed (status=${status}). Keep HF_DATASETS_CACHE=${HF_DATASETS_CACHE} for debugging."
  fi
}
trap cleanup EXIT

PIPE_DIR=/NER_Method

# =========================
# config
# =========================

data_dir=/NER_Data/re3d_converted_100_top5_sent
out_root=/NER_Method/Outputs/re3d_converted_100_top5_pipe8_${SLURM_JOB_ID}_1
id_column_name=doc_id

# data_dir=/NER_Data/gum_processed_bio
# out_root=/NER_Method/Outputs/gum_processed_bio_${SLURM_JOB_ID}
# id_column_name=doc_id


# data_dir=/NER_Data/cross_ner_common5
# out_root=/NER_Method/Outputs/cross_ner_common5_${SLURM_JOB_ID}
# id_column_name=id

# sbatch NER_Method/run_all.sh


text_column_name=tokens
label_column_name=ner_tags
group_col=source

train_file_init="${data_dir}/train.jsonl"
val_file="${data_dir}/val.jsonl"
test_file="${data_dir}/test.jsonl"

ner_model=microsoft/deberta-v3-base
# ner_model=answerdotai/ModernBERT-base

bge_model=BAAI/bge-large-en-v1.5

# aug_llm=Qwen/Qwen3-32B
# aug_llm=Qwen/Qwen3-14B
aug_llm=microsoft/phi-4
LLM_FAMILY="phi"
# qwen

# hyperparameters
train_epochs_per_round=1
max_seq_length=512
lr=3e-5
bs_train=16
bs_eval=16
seed=42

n_neighbors=15
resolution=1.0

alpha=0.1
gap_threshold=0.1
gap_per_uid_want=2  

gap_max_augment=80
gap_move_frac=0.2
gap_size_exp=0.8
gap_min_slice_size=50

augment_num_candidates=20
augment_max_new_tokens=280
augment_temperature=0.7
augment_top_p=0.8
augment_top_k=20
augment_min_p=0.0

# =========================
# outputs + logs
# =========================
mkdir -p "${out_root}"

log_dir="NER_Method/logs_phi-4"
mkdir -p "${log_dir}"
log_file="${log_dir}/all_${SLURM_JOB_ID}.log"
exec > >(tee -a "${log_file}") 2>&1

echo "[INFO] out_root=${out_root}"
echo "[INFO] train_file_init=${train_file_init}"

get_latest_ckpt() {
  local d="$1"
  local ckpts=( "${d}"/checkpoint-* )
  if [ ${#ckpts[@]} -eq 0 ]; then
    return 1
  fi
  ls -dt "${d}"/checkpoint-* | head -n 1
}

# =========================
# pipeline
# =========================
current_train_file="${train_file_init}"
prev_ckpt=""   # after round1, becomes a checkpoint dir

for round in $(seq 1 8); do
  echo ""
  echo "============================================================"
  echo "[ROUND ${round}/8] current_train_file=${current_train_file}"
  if [ -n "${prev_ckpt}" ]; then
    echo "[ROUND ${round}/8] prev_ckpt=${prev_ckpt}"
  fi
  echo "============================================================"

  round_dir="${out_root}/round${round}"
  mkdir -p "${round_dir}"

  train_out="${round_dir}/train_export"
  export_dir="${train_out}/export"

  # round1: base model
  # round2+: load weights from prev_ckpt (NO resume_from_checkpoint, so it will NOT skip training)
  model_path="${ner_model}"
  if [ -n "${prev_ckpt}" ]; then
    model_path="${prev_ckpt}"
  fi

  echo "[ROUND ${round}] TRAIN+EXPORT -> ${train_out}"
  python -u "${PIPE_DIR}/train_ner.py" \
    --model_name_or_path "${model_path}" \
    --cache_dir "${HF_HOME}" \
    --do_train --do_eval --do_predict \
    --train_file      "${current_train_file}" \
    --validation_file "${val_file}" \
    --test_file       "${test_file}" \
    --text_column_name  "${text_column_name}" \
    --label_column_name "${label_column_name}" \
    --id_column_name "${id_column_name}" \
    --group_column_name "${group_col}" \
    --export_predictions True \
    --output_dir "${train_out}" \
    --per_device_train_batch_size "${bs_train}" \
    --per_device_eval_batch_size  "${bs_eval}" \
    --learning_rate "${lr}" \
    --num_train_epochs "${train_epochs_per_round}" \
    --max_seq_length "${max_seq_length}" \
    --return_entity_level_metrics True \
    --logging_steps 50 \
    --save_total_limit 2 \
    --save_strategy epoch \
    --eval_strategy epoch \
    --load_best_model_at_end True \
    --metric_for_best_model combined_score \
    --greater_is_better True \
    --seed "${seed}" \
    --overwrite_output_dir

  latest_ckpt="$(get_latest_ckpt "${train_out}")" || {
    echo "[ERROR] No checkpoint-* found in ${train_out}. Cannot continue."
    exit 1
  }
  echo "[ROUND ${round}] latest_ckpt=${latest_ckpt}"
  prev_ckpt="${latest_ckpt}"

  if [ "${round}" -eq 8 ]; then
    echo "[ROUND ${round}] final round done."
    break
  fi

  slice_dir="${round_dir}/slicing"
  mkdir -p "${slice_dir}"
  echo "[ROUND ${round}] SLICING -> ${slice_dir}"
  python -u "${PIPE_DIR}/slicing.py" \
    --train_file "${current_train_file}" \
    --export_dir "${export_dir}" \
    --output_dir "${slice_dir}" \
    --embedding_model_path "${bge_model}" \
    --text_column "${text_column_name}" \
    --id_column "${id_column_name}" \
    --embedding_cache "${slice_dir}/bge_embeddings.npy" \
    --batch_size 64 \
    --device cuda \
    --n_neighbors "${n_neighbors}" \
    --resolution "${resolution}" \
    --alpha "${alpha}"

  gap_dir="${round_dir}/gap"
  mkdir -p "${gap_dir}"
  plan_file="${gap_dir}/augmentation_plan.json"
  echo "[ROUND ${round}] GAP_GEN -> ${gap_dir}"
  python -u "${PIPE_DIR}/gap_gen.py" \
    --train_file "${current_train_file}" \
    --id_column "${id_column_name}" \
    --export_dir "${export_dir}" \
    --slicing_dir "${slice_dir}" \
    --output_dir "${gap_dir}" \
    --threshold "${gap_threshold}" \
    --max_augment "${gap_max_augment}" \
    --move_frac "${gap_move_frac}" \
    --size_exp "${gap_size_exp}" \
    --min_slice_size "${gap_min_slice_size}" \
    --per_uid_want "${gap_per_uid_want}"

  if [ ! -f "${plan_file}" ]; then
    echo "[ERROR] plan_file not found: ${plan_file}"
    exit 1
  fi

  next_train_file="${round_dir}/train_aug_round${round}.jsonl"
  echo "[ROUND ${round}] AUGMENT -> ${next_train_file}"
  python -u "${PIPE_DIR}/augment.py" \
    --train_file "${current_train_file}" \
    --plan_file "${plan_file}" \
    --output_file "${next_train_file}" \
    --model_path "${aug_llm}" \
    --llm_family "${LLM_FAMILY}" \
    --embedding_model_path "${bge_model}" \
    --embed_batch_size 64 \
    --id_column "${id_column_name}" \
    --tokens_column "${text_column_name}" \
    --tags_column "${label_column_name}" \
    --extra_tag_columns "" \
    --num_candidates "${augment_num_candidates}" \
    --max_new_tokens "${augment_max_new_tokens}" \
    --temperature "${augment_temperature}" \
    --top_p "${augment_top_p}" \
    --top_k "${augment_top_k}" \
    --min_p "${augment_min_p}" \
    --max_out_tokens 0 \
    --export_dir "${export_dir}" \
    --ner_model_path "${prev_ckpt}"

  if [ ! -s "${next_train_file}" ]; then
    echo "[ERROR] next_train_file missing or empty: ${next_train_file}"
    exit 1
  fi

  current_train_file="${next_train_file}"
done

echo ""
echo "[DONE] out_root=${out_root}"
echo "[DONE] final_round_train_file=${current_train_file}"
echo "[DONE] final_ckpt=${prev_ckpt}"
