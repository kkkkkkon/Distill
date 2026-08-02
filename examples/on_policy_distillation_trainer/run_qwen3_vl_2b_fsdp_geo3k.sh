#!/usr/bin/env bash
# On-policy distillation | vision (Qwen3-VL) | vLLM rollout | FSDP training | NVIDIA GPUs

set -xeuo pipefail

export CUDA_VISIBLE_DEVICES=0,1,3,5,6,7

# ---- user-adjustable ----
STUDENT_MODEL=${STUDENT_MODEL:-Qwen/Qwen3-VL-2B-Instruct}
TEACHER_MODEL=${TEACHER_MODEL:-Qwen/Qwen3-VL-8B-Instruct}

NNODES=${NNODES:-1}
NGPUS_PER_NODE=${NGPUS_PER_NODE:-4}
TEACHER_WORLD_SIZE=${TEACHER_WORLD_SIZE:-2}

# Use reverse KL on the teacher top-k support as the policy-gradient advantage.
distillation_loss_mode=${DISTILLATION_LOSS_MODE:-reverse_kl_topk} # reverse_kl_topk mixed_kl
mixed_kl_alpha=${MIXED_KL_ALPHA:-0.5}
use_policy_gradient=${USE_POLICY_GRADIENT:-false}
distillation_topk=${DISTILLATION_TOPK:-32}

train_batch_size=${TRAIN_BATCH_SIZE:-128}
ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE:-128}
max_prompt_length=${MAX_PROMPT_LENGTH:-2048}
max_response_length=${MAX_RESPONSE_LENGTH:-8192}
ppo_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN_PER_GPU:-24576}
IMAGE_MIN_PIXELS=${IMAGE_MIN_PIXELS:-200704}
IMAGE_MAX_PIXELS=${IMAGE_MAX_PIXELS:-1003520}

actor_lr=${ACTOR_LR:-1e-6}

rollout_tp=${ROLLOUT_TP:-1}
rollout_gpu_mem_util=${ROLLOUT_GPU_MEM_UTIL:-0.8}
teacher_tp=${TEACHER_TP:-1}
teacher_gpu_mem_util=${TEACHER_GPU_MEM_UTIL:-0.8}

total_epochs=${TOTAL_EPOCHS:-5}
save_freq=${SAVE_FREQ:-5}
max_actor_ckpt_to_keep=${MAX_ACTOR_CKPT_TO_KEEP:-1}
test_freq=${TEST_FREQ:-5}

project_name=${PROJECT_NAME:-verl_distill_geo3k}
policy_gradient_tag="pg${use_policy_gradient^}"
experiment_name=${EXPERIMENT_NAME:-qwen3_vl_2b_from_qwen3_vl_fsdp_b${train_batch_size}_res${max_response_length}_ep${total_epochs}_${policy_gradient_tag}_${distillation_loss_mode}}
# ---- end user-adjustable ----

train_file=${TRAIN_FILE:-dataset/hiyouga/data/train-00000-of-00001.parquet}
val_file=${VAL_FILE:-dataset/hiyouga/data/validation-00000-of-00001.parquet}

format_prompt=${FORMAT_PROMPT:-examples/on_policy_distillation_trainer/math.jinja}
data_source=${DATA_SOURCE:-hiyouga/geometry3k}
ground_truth_key=${GROUND_TRUTH_KEY:-answer}

max_num_tokens=$(( max_prompt_length + max_response_length + 1 ))
########################### parameter arrays ###########################

DATA=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
    data.train_files="['$train_file']"
    data.val_files="['$val_file']"
    data.train_batch_size=${train_batch_size}
    data.max_prompt_length=${max_prompt_length}
    data.max_response_length=${max_response_length}
    data.filter_overlong_prompts=False
    data.truncation='error'
    data.prompt_key=problem
    data.format_prompt=${format_prompt}
    data.default_data_source=${data_source}
    data.ground_truth_key=${ground_truth_key}
    data.image_key=images
    data.image_min_pixels=${IMAGE_MIN_PIXELS}
    data.image_max_pixels=${IMAGE_MAX_PIXELS}
)

MODEL=(
    actor_rollout_ref.model.path="$STUDENT_MODEL"
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=True
)

ACTOR=(
    actor_rollout_ref.actor.optim.lr=${actor_lr}
    actor_rollout_ref.actor.ppo_mini_batch_size=${ppo_mini_batch_size}
    actor_rollout_ref.actor.use_dynamic_bsz=True
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${ppo_max_token_len_per_gpu}
    actor_rollout_ref.actor.fsdp_config.param_offload=False
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False
)

ROLLOUT=(
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.tensor_model_parallel_size=${rollout_tp}
    actor_rollout_ref.rollout.gpu_memory_utilization=${rollout_gpu_mem_util}
    actor_rollout_ref.rollout.n=4
    actor_rollout_ref.rollout.max_model_len=${max_num_tokens}
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${ppo_max_token_len_per_gpu}
)

TRAINER=(
    trainer.balance_batch=True
    trainer.logger='["console","swanlab"]'
    trainer.project_name=${project_name}
    trainer.experiment_name=${experiment_name}
    trainer.n_gpus_per_node=${NGPUS_PER_NODE}
    trainer.nnodes=${NNODES}
    trainer.val_before_train=False
    trainer.save_freq=${save_freq}
    trainer.max_actor_ckpt_to_keep=${max_actor_ckpt_to_keep}
    trainer.test_freq=${test_freq}
    trainer.total_epochs=${total_epochs}
)

EXTRA=(
    distillation.enabled=True
    distillation.n_gpus_per_node=${TEACHER_WORLD_SIZE}
    distillation.nnodes=${NNODES}
    distillation.teacher_models.teacher_model.model_path="$TEACHER_MODEL"
    distillation.teacher_models.teacher_model.inference.tensor_model_parallel_size=${teacher_tp}
    distillation.teacher_models.teacher_model.inference.name=vllm
    distillation.teacher_models.teacher_model.inference.gpu_memory_utilization=${teacher_gpu_mem_util}
    distillation.teacher_models.teacher_model.inference.max_model_len=${max_num_tokens}
    distillation.distillation_loss.loss_mode=${distillation_loss_mode}
    distillation.distillation_loss.topk=${distillation_topk}
    distillation.distillation_loss.mixed_kl_alpha=${mixed_kl_alpha}
    distillation.distillation_loss.use_task_rewards=False
    distillation.distillation_loss.use_policy_gradient=${use_policy_gradient}
    distillation.distillation_loss.loss_max_clamp=10.0
    distillation.distillation_loss.log_prob_min_clamp=-10.0
)

########################### launch ###########################
python3 -m verl.trainer.main_ppo \
    "${DATA[@]}" \
    "${MODEL[@]}" \
    "${ACTOR[@]}" \
    "${ROLLOUT[@]}" \
    "${TRAINER[@]}" \
    "${EXTRA[@]}" \
    "$@"
