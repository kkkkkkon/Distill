# On-Policy Distillation

This trainer jointly trains a student model with policy-gradient on-policy rollouts and a distillation loss against a frozen teacher model served by a separate Ray cluster. Compared to pure SFT from teacher generations, on-policy distillation typically closes more of the teacher/student gap at the same compute budget.

## Canonical Scripts

| Script                          | Teachers | Modality   | Infer | Train    | Platform |
|---------------------------------|----------|------------|-------|----------|----------|
| `run_qwen3_8b_fsdp.sh`          | single   | text       | vLLM  | FSDP     | NVIDIA   |
| `run_qwen3_8b_megatron.sh`      | single   | text       | vLLM  | Megatron | NVIDIA   |
| `run_qwen3_vl_8b_fsdp.sh`       | single   | VL         | vLLM  | FSDP     | NVIDIA   |
| `run_qwen3_8b_mopd_fsdp.sh`     | multi    | text + VL  | vLLM  | FSDP     | NVIDIA   |

Override `STUDENT_MODEL` and `TEACHER_MODEL` via env vars to swap model pairs in
the single-teacher scripts. The MOPD script exposes per-teacher overrides.

## Key Flags

- `distillation.enabled=True`
- `distillation.teacher_models.teacher_model.model_path=<HF path>` (single-teacher)
- `+distillation.teacher_models.<name>.{key,model_path,num_replicas,inference.*}` (multi-teacher)
- `distillation.distillation_loss.loss_mode=reverse_kl` uses the sampled-token reverse-KL estimator with policy gradient
- `distillation.distillation_loss.loss_mode={k3, forward_kl_topk, reverse_kl_topk, mixed_kl, ...}` selects distributional losses; they support direct backprop or detached policy-gradient advantages
- `distillation.distillation_loss.mixed_kl_alpha=0.5` weights forward KL; reverse KL receives `0.5`
- `distillation.distillation_loss.use_policy_gradient=True|False`
- `distillation.distillation_loss.topk=64`

## Perp / Visual Delta Distillation

`run_qwen3_vl_2b_geo3k_perp_fsdp.sh` inherits every training default from
`run_qwen3_vl_2b_fsdp_geo3k.sh` and replaces the ordinary teacher objective
with a token-level visual delta:

```text
log p_teacher(token | full image) - log p_teacher(token | patch-masked image)
```

The feature is disabled by default. It requires all three settings below:

- `distillation.visual_delta.enabled=True`
- `distillation.distillation_loss.loss_mode=visual_delta`
- `distillation.distillation_loss.use_policy_gradient=True`

Masking defaults to 70% of 14x14 image patches. Override it with
`VISUAL_DELTA_MASK_RATIO`, `VISUAL_DELTA_REWARD_SCALE`, `VISUAL_DELTA_PATCH_SIZE`,
`VISUAL_DELTA_MASK_FILL_VALUE`, and `VISUAL_DELTA_SEED`. Enabling this mode
performs two teacher-forcing passes per student trajectory (full and masked);
the student always rolls out from the full image.

`VISUAL_DELTA_REWARD_SCALE` defaults to `1.0` and multiplies the computed
full-minus-masked delta before it becomes the policy-gradient advantage. Use a
smaller value such as `0.1` or `0.2` to weaken the visual-delta update.
