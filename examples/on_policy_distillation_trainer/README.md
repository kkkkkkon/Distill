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
`run_qwen3_vl_2b_fsdp_geo3k.sh` and corrects the full-image teacher top-k
distribution using an image-masked counterfactual. For each full-image top-k
token `i`:

```text
visual_delta_i = log_p_teacher_full(i) - log_p_teacher_masked(i)
corrected_logit_i = log_p_teacher_full(i) + reward_scale * visual_delta_i
```

The corrected logits are normalized while preserving the original teacher
top-k probability mass, then used by reverse-KL-top-k:

```text
loss = reverse_kl_topk(student, corrected_teacher_topk)
```

This keeps the full supervised distributional gradient when
`USE_POLICY_GRADIENT=false`. The full-image teacher selects the per-position
token set `T`; the masked vLLM worker computes normalized log-probabilities for
those exact IDs. It normalizes over the complete vocabulary on-device and only
returns `[sequence_length, topk]`, avoiding a full-vocabulary result transfer.

The feature is disabled by default. The wrapper enables these settings:

- `distillation.visual_delta.enabled=True`
- `distillation.distillation_loss.loss_mode=reverse_kl_topk`
- `distillation.distillation_loss.use_policy_gradient=False`

Masking defaults to 70% of 14x14 image patches. Override it with
`VISUAL_DELTA_MASK_RATIO`, `VISUAL_DELTA_REWARD_SCALE`, `VISUAL_DELTA_PATCH_SIZE`,
`VISUAL_DELTA_MASK_FILL_VALUE`, and `VISUAL_DELTA_SEED`. Enabling this mode
performs two teacher-forcing passes per student trajectory: full-image top-k and
masked-image targeted scoring on the same top-k IDs. Exact top-k Visual Delta
currently requires the vLLM teacher backend. The student always rolls out from
the full image.

In this wrapper, `VISUAL_DELTA_REWARD_SCALE` defaults to `0.01` and controls
how strongly the full-minus-masked delta redistributes teacher top-k mass. The
underlying config default remains `1.0` for other launchers.
