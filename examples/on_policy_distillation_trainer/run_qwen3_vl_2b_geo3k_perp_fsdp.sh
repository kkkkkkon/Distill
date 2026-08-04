#!/usr/bin/env bash
# Reverse-KL + Visual Delta Distillation wrapper for the canonical Qwen3-VL Geo3K run.
# All training defaults are inherited from run_qwen3_vl_2b_fsdp_geo3k.sh.
# Visual Delta corrects the reverse-KL-top-k teacher distribution directly.

set -euo pipefail

visual_delta_mask_ratio=${VISUAL_DELTA_MASK_RATIO:-0.7}
visual_delta_reward_scale=${VISUAL_DELTA_REWARD_SCALE:-1.0}
visual_delta_patch_size=${VISUAL_DELTA_PATCH_SIZE:-14}
visual_delta_mask_fill_value=${VISUAL_DELTA_MASK_FILL_VALUE:-0}
visual_delta_seed=${VISUAL_DELTA_SEED:-0}

# Keep checkpoint names disjoint from ordinary OPD while preserving the
# existing batch/response/epoch/policy-gradient tags.
train_batch_size=${TRAIN_BATCH_SIZE:-128}
max_response_length=${MAX_RESPONSE_LENGTH:-8192}
total_epochs=${TOTAL_EPOCHS:-2}


export DISTILLATION_LOSS_MODE=reverse_kl_topk
export USE_POLICY_GRADIENT=false
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen3_vl_2b_from_qwen3_vl_fsdp_perp_lambda${visual_delta_reward_scale}_b${train_batch_size}_res${max_response_length}_ep${total_epochs}_pgFalse_${DISTILLATION_LOSS_MODE}}

exec bash examples/on_policy_distillation_trainer/run_qwen3_vl_2b_fsdp_geo3k.sh \
    distillation.visual_delta.enabled=True \
    distillation.visual_delta.reward_scale=${visual_delta_reward_scale} \
    distillation.visual_delta.mask_ratio=${visual_delta_mask_ratio} \
    distillation.visual_delta.patch_size=${visual_delta_patch_size} \
    distillation.visual_delta.mask_fill_value=${visual_delta_mask_fill_value} \
    distillation.visual_delta.seed=${visual_delta_seed} \
    "$@"
