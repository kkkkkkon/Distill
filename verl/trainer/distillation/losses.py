# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import torch
from tensordict import TensorDict

from verl.base_config import BaseConfig
from verl.trainer.ppo.core_algos import agg_loss, get_policy_loss_fn, kl_penalty
from verl.utils.metric import AggregationType, Metric
from verl.workers.config import ActorConfig, DistillationConfig, DistillationLossConfig
from verl.workers.utils.losses import ppo_loss
from verl.workers.utils.padding import no_padding_2_padding

DistillationLossFn = Callable[
    [
        ActorConfig,  # actor_config
        DistillationConfig,  # distillation_config
        dict,  # model_output
        TensorDict,  # micro batch input
    ],
    tuple[torch.Tensor, dict[str, Any]],
]


def is_distillation_enabled(config: Optional[DistillationConfig]) -> bool:
    """Check if distillation is enabled based on the provided configuration."""
    if config is None:
        return False
    return config.enabled


def is_distillation_only(config: DistillationConfig | None) -> bool:
    """Whether actor forward can omit current-policy log probabilities."""
    if not is_distillation_enabled(config):
        return False
    loss_config = config.distillation_loss
    return (
        loss_config.loss_settings.use_topk and not loss_config.use_task_rewards and not loss_config.use_policy_gradient
    )


@dataclass
class DistillationLossSettings(BaseConfig):
    """
    Settings for a distillation loss function to be registered.

    Args:
        names (str | list[str]): Name(s) to register the distillation loss function under.
        use_topk (bool): Whether the loss function uses top-k log probabilities.
        use_estimator (bool): Whether the loss function uses single-sample KL estimators.
    """

    names: str | list[str] = field(default_factory=list)
    use_topk: bool = False
    use_estimator: bool = False

    _mutable_fields = {"names"}

    def __post_init__(self):
        self.names = [self.names] if isinstance(self.names, str) else self.names
        if sum([self.use_topk, self.use_estimator]) != 1:
            raise ValueError(
                f"Expected only one of use_estimator, use_topk, but got {self.use_estimator=}, {self.use_topk=}."
            )


DISTILLATION_LOSS_REGISTRY: dict[str, DistillationLossFn] = {}
DISTILLATION_SETTINGS_REGISTRY: dict[str, DistillationLossSettings] = {}


def register_distillation_loss(
    loss_settings: DistillationLossSettings,
) -> Callable[[DistillationLossFn], DistillationLossFn]:
    """Register a distillation loss function with the given name."""

    def decorator(func: DistillationLossFn) -> DistillationLossFn:
        for name in loss_settings.names:
            if name in DISTILLATION_LOSS_REGISTRY:
                raise ValueError(f"Distillation loss function with name '{name}' is already registered.")
            DISTILLATION_LOSS_REGISTRY[name] = func
            DISTILLATION_SETTINGS_REGISTRY[name] = loss_settings
        return func

    return decorator


def get_distillation_loss_fn(loss_name: str) -> DistillationLossFn:
    """Get the distillation loss function with a given name."""
    if loss_name not in DISTILLATION_LOSS_REGISTRY:
        raise ValueError(
            f"Unsupported loss mode: {loss_name}. Supported modes are: {list(DISTILLATION_LOSS_REGISTRY.keys())}"
        )
    return DISTILLATION_LOSS_REGISTRY[loss_name]


def get_distillation_loss_settings(loss_name: str) -> DistillationLossSettings:
    """Get the distillation loss settings with a given name."""
    if loss_name not in DISTILLATION_SETTINGS_REGISTRY:
        raise ValueError(
            f"Unsupported loss mode: {loss_name}. Supported modes are: {list(DISTILLATION_SETTINGS_REGISTRY.keys())}"
        )
    return DISTILLATION_SETTINGS_REGISTRY[loss_name]


def compute_distillation_loss_range(
    distillation_losses: torch.Tensor, response_mask: torch.Tensor
) -> dict[str, Metric]:
    """Compute min and max distillation loss over valid response tokens."""
    if response_mask.is_nested:
        distillation_losses_response = distillation_losses[response_mask.bool().to_padded_tensor(False)]
    else:
        distillation_losses_response = distillation_losses[response_mask.bool()]
    return {
        "distillation/loss_min": Metric(AggregationType.MIN, distillation_losses_response.min()),
        "distillation/loss_max": Metric(AggregationType.MAX, distillation_losses_response.max()),
    }


def _apply_visual_delta_to_teacher_topk(
    teacher_topk_log_probs: torch.Tensor,
    visual_delta: torch.Tensor,
    correction_scale: float,
) -> torch.Tensor:
    """Redistribute teacher top-k mass using aligned visual deltas.

    ``full_logprob + scale * (full_logprob - masked_logprob)`` increases the
    relative target weight of tokens whose teacher probability depends on the
    image. Renormalization preserves the original truncated top-k mass, so the
    existing top-k KL remains well-defined and comparable in scale.
    """
    assert teacher_topk_log_probs.is_nested and visual_delta.is_nested
    assert teacher_topk_log_probs.shape == visual_delta.shape
    full_values = teacher_topk_log_probs.values()
    delta_values = visual_delta.values()
    full_values_fp32 = full_values.float()
    corrected_logits = full_values_fp32 + correction_scale * delta_values.float()
    topk_log_mass = torch.logsumexp(full_values_fp32, dim=-1, keepdim=True)
    corrected_values = torch.log_softmax(corrected_logits, dim=-1) + topk_log_mass
    return torch.nested.nested_tensor_from_jagged(
        corrected_values.to(full_values.dtype),
        offsets=teacher_topk_log_probs.offsets(),
    )


def compute_topk_loss(
    config: ActorConfig,
    distillation_config: DistillationConfig,
    data: TensorDict,
    student_logits: torch.Tensor,
    data_format: str,
) -> torch.Tensor:
    """Compute the topk loss in logit processor.

    Returns:
    - distillation_losses: (bsz, seqlen/cp_size)
    - student_mass: (bsz, seqlen/cp_size)
    - teacher_mass: (bsz, seqlen/cp_size)
    """
    loss_mode = distillation_config.distillation_loss.loss_mode
    loss_fn_names = {
        "forward_kl_topk": "compute_forward_kl_topk",
        "reverse_kl_topk": "compute_reverse_kl_topk",
        "mixed_kl": "compute_mixed_kl_topk",
    }
    if loss_mode not in loss_fn_names:
        raise ValueError(f"Unsupported top-k distillation loss mode: {loss_mode}")
    loss_fn_name = loss_fn_names[loss_mode]

    match config.strategy:
        # VeOmni uses FSDP2 internally, so its loss computation is identical to FSDP.
        case "fsdp" | "veomni":
            import verl.trainer.distillation.fsdp.losses as fsdp_losses

            distillation_loss_fn = getattr(fsdp_losses, loss_fn_name)
        case "megatron":
            import verl.trainer.distillation.megatron.losses as megatron_losses

            distillation_loss_fn = getattr(megatron_losses, loss_fn_name)
        case _:
            raise NotImplementedError(f"Unsupported strategy: {config.strategy=}")

    topk = distillation_config.distillation_loss.topk
    assert topk is not None
    teacher_topk_log_probs = data["teacher_logprobs"]
    teacher_topk_ids = data["teacher_ids"]
    if distillation_config.visual_delta.enabled:
        # Layout: K full-image top-k scores followed by K aligned Visual
        # Deltas for those same token IDs.
        assert teacher_topk_log_probs.shape[-1] == 2 * topk
        assert teacher_topk_ids.shape[-1] == topk
        visual_delta = teacher_topk_log_probs[..., topk:]
        teacher_topk_log_probs = teacher_topk_log_probs[..., :topk]
        teacher_topk_log_probs = _apply_visual_delta_to_teacher_topk(
            teacher_topk_log_probs=teacher_topk_log_probs,
            visual_delta=visual_delta,
            correction_scale=distillation_config.visual_delta.reward_scale,
        )
    outputs = distillation_loss_fn(
        student_logits=student_logits,
        teacher_topk_log_probs=teacher_topk_log_probs,
        teacher_topk_ids=teacher_topk_ids,
        config=distillation_config,
        data_format=data_format,
    )

    expected_shape = student_logits.shape[:2]
    for k, v in outputs.items():
        assert v.shape == expected_shape, f"Expected shape {expected_shape}, but got {v.shape} for {k=}."

    return outputs


def distillation_ppo_loss(
    config: ActorConfig,
    distillation_config: Optional[DistillationConfig],
    model_output: dict = None,
    data: TensorDict = None,
    dp_group=None,
    student_logits: torch.Tensor = None,
    data_format: str = "thd",
):
    """Loss function used both for logit processor and final policy loss.
    - student_logits is not None, compute the topk loss in logit processor.
    - student_logits is None, compute final policy loss.

    [split sequence across sp/cp groups]
                   |
    [model forward and output logits: (bsz, seqlen/cp_size, vocab_size/tp_size)]
                   |
    [logits processor compute topk loss: (bsz, seqlen/cp_size)]
                   |
    [all gather topk loss across sp/cp groups: (bsz, seqlen)]
                   |
    [combine topk loss with policy loss]

    Args:
        config: Actor configuration.
        distillation_config: Distillation configuration.
        model_output: Model output, including log_probs, entropy.
        data: Micro input batch, contains
          - teacher_logprobs: (bsz, seqlen, topk)
          - teacher_ids: (bsz, seqlen, topk)
        student_logits: (bsz, seqlen/cp_size, vocab_size/tp_size).
        data_format: "thd" or "bshd", models not support THD format, e.g GPT-OSS, Qwen3.5

    Returns:
    - student_logits is not None, return the topk loss tensor (bsz, seqlen/cp_size).
    - student_logits is None, return the final policy loss scalar and metrics.
    """

    # Called as logits processor
    if student_logits is not None:
        return compute_topk_loss(config, distillation_config, data, student_logits, data_format)

    # Called as final policy loss
    distillation_loss_config = distillation_config.distillation_loss
    distill_loss, distill_metrics = distillation_loss(config, distillation_config, model_output, data)
    if not distillation_loss_config.use_task_rewards and not distillation_loss_config.use_policy_gradient:
        # no need to compute policy loss
        policy_loss = 0.0
        policy_metrics = {}
    else:
        policy_loss, policy_metrics = ppo_loss(config, model_output, data, dp_group)
        if not distillation_loss_config.use_task_rewards:
            policy_loss = 0.0

    # Combine distillation with policy loss
    policy_metrics.update(distill_metrics)
    distillation_loss_coef = (
        distillation_loss_config.distillation_loss_coef if distillation_loss_config.use_task_rewards else 1.0
    )
    policy_loss += distill_loss * distillation_loss_coef
    policy_metrics["distillation/loss"] = Metric(value=distill_loss, aggregation=AggregationType.SUM)

    return policy_loss, policy_metrics


def _compute_policy_gradient_loss(
    config: ActorConfig,
    loss_config: DistillationLossConfig,
    model_output: dict,
    data: TensorDict,
    advantages: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Apply the configured policy loss to detached token-level advantages."""
    policy_loss_fn = get_policy_loss_fn(loss_config.policy_loss_mode)
    for key, value in config.global_batch_info.items():
        loss_config.global_batch_info[key] = value

    log_prob = no_padding_2_padding(model_output["log_probs"], data)
    old_log_prob = data["old_log_probs"]
    if old_log_prob.is_nested:
        old_log_prob = old_log_prob.to_padded_tensor(0.0)
    response_mask = data["response_mask"]
    if response_mask.is_nested:
        response_mask = response_mask.to_padded_tensor(False)

    assert log_prob.shape == old_log_prob.shape == advantages.shape == response_mask.shape
    return policy_loss_fn(
        old_log_prob=old_log_prob,
        log_prob=log_prob,
        advantages=advantages.detach(),
        response_mask=response_mask,
        loss_agg_mode=config.loss_agg_mode,
        config=loss_config,
        rollout_is_weights=data.get("rollout_is_weights", None),
    )


def distillation_loss(
    config: ActorConfig,
    distillation_config: DistillationConfig,
    model_output: dict,
    data: TensorDict,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """
    Compute the distillation loss and related metrics.

    Returns:
    - distillation_loss: Aggregated distillation loss scalar.
    - distillation_metrics: Dictionary of metrics.
    """
    assert distillation_config is not None
    loss_config: DistillationLossConfig = distillation_config.distillation_loss
    distillation_loss_fn = get_distillation_loss_fn(loss_config.loss_mode)
    distillation_losses, distillation_metrics = distillation_loss_fn(
        config=config,
        distillation_config=distillation_config,
        model_output=model_output,
        data=data,
    )
    response_mask = data["response_mask"]
    loss_agg_mode = config.loss_agg_mode

    distillation_metrics.update(
        compute_distillation_loss_range(distillation_losses=distillation_losses, response_mask=response_mask)
    )
    if loss_config.loss_max_clamp is not None:
        # clamping min is for k1 loss which can be negative
        distillation_losses = distillation_losses.clamp(min=-loss_config.loss_max_clamp, max=loss_config.loss_max_clamp)

    if loss_config.use_policy_gradient:
        # Use negative distillation loss as reward, as done by https://thinkingmachines.ai/blog/on-policy-distillation/.
        distillation_loss, pg_metrics = _compute_policy_gradient_loss(
            config=config,
            loss_config=loss_config,
            model_output=model_output,
            data=data,
            advantages=-distillation_losses.detach(),
        )
        pg_metrics = {f"distillation/{k[len('actor/') :]}": v for k, v in pg_metrics.items()}
        distillation_metrics.update(pg_metrics)
    else:
        # Directly backpropagate distillation loss as a supervised loss, as in https://arxiv.org/abs/2306.13649.
        if response_mask.is_nested:
            response_mask = response_mask.to_padded_tensor(False)
        distillation_loss = agg_loss(
            loss_mat=distillation_losses,
            loss_mask=response_mask,
            loss_agg_mode=loss_agg_mode,
            **config.global_batch_info,
        )

    return distillation_loss, distillation_metrics


@register_distillation_loss(
    DistillationLossSettings(names=["forward_kl_topk", "reverse_kl_topk", "mixed_kl"], use_topk=True)
)  # type: ignore[arg-type]
def compute_forward_kl_topk(
    config: ActorConfig,
    distillation_config: DistillationConfig,
    model_output: dict,
    data: TensorDict,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Collect top-k KL distillation loss and related metrics.

    Returns:
    - distillation_losses: (bsz, resp_len)
    - distillation_metrics: Dictionary of metrics.
    """
    # topk loss has been computed in logits processor
    distillation_losses = no_padding_2_padding(model_output["distillation_losses"], data)
    student_mass = no_padding_2_padding(model_output["student_mass"], data)
    teacher_mass = no_padding_2_padding(model_output["teacher_mass"], data)
    overlap_count = model_output.get("overlap_count")
    overlap_token_advantage = model_output.get("overlap_token_advantage")
    if overlap_count is not None and overlap_token_advantage is not None:
        overlap_count = no_padding_2_padding(overlap_count, data)
        overlap_token_advantage = no_padding_2_padding(overlap_token_advantage, data)
    if data["response_mask"].is_nested:
        response_mask_bool = data["response_mask"].bool().to_padded_tensor(False)
    else:
        response_mask_bool = data["response_mask"].bool()
    assert distillation_losses.shape == student_mass.shape == teacher_mass.shape == response_mask_bool.shape

    overlap_metrics = {}
    if overlap_count is not None and overlap_token_advantage is not None:
        assert overlap_count.shape == overlap_token_advantage.shape == response_mask_bool.shape
        valid_overlap_count = overlap_count[response_mask_bool]
        k = distillation_config.distillation_loss.topk
        assert k is not None
        # Diagnostics for tracking teacher/student top-k overlap in OPD, following
        # "Rethinking On-Policy Distillation of Large Language Models" (arXiv:2604.13016):
        # overlap ratio and average teacher-token KL contribution on overlapped tokens.
        overlap_metrics["distillation/overlap_ratio"] = (valid_overlap_count.float().mean() / k).item()
        overlap_position_mask = response_mask_bool & (overlap_count > 0)
        if overlap_position_mask.any():
            overlap_metrics["distillation/overlap_token_advantage"] = (
                overlap_token_advantage[overlap_position_mask].mean().item()
            )
        else:
            overlap_metrics["distillation/overlap_token_advantage"] = 0.0

    # Log amount of mass in the top-k log probabilities for both student and teacher.
    student_mass = student_mass[response_mask_bool]
    teacher_mass = teacher_mass[response_mask_bool]
    distillation_metrics = {
        "distillation/student_mass": student_mass.mean().item(),
        "distillation/student_mass_min": Metric(AggregationType.MIN, student_mass.min()),
        "distillation/student_mass_max": Metric(AggregationType.MAX, student_mass.max()),
        "distillation/teacher_mass": teacher_mass.mean().item(),
        "distillation/teacher_mass_min": Metric(AggregationType.MIN, teacher_mass.min()),
        "distillation/teacher_mass_max": Metric(AggregationType.MAX, teacher_mass.max()),
        **overlap_metrics,
    }

    # Log-ratio clamping can break exact KL non-negativity; also guard against
    # small negative values from floating-point roundoff.
    distillation_losses = distillation_losses.clamp_min(0.0)

    visual_delta_config = getattr(distillation_config, "visual_delta", None)
    if visual_delta_config is not None and visual_delta_config.enabled:
        # The top-k KL was already computed from the Visual-Delta-corrected
        # teacher distribution in ``compute_topk_loss``. Collect diagnostics
        # from the packed per-candidate deltas here.
        assert distillation_config.distillation_loss.loss_mode == "reverse_kl_topk"
        visual_delta = _extract_visual_delta(data, distillation_config)
        _, visual_delta_metrics = _scale_visual_delta(
            visual_delta, response_mask_bool, visual_delta_config.reward_scale
        )
        distillation_metrics.update(visual_delta_metrics)
        distillation_metrics["distillation/visual_delta_corrected_kl_mean"] = Metric(
            AggregationType.MEAN, distillation_losses[response_mask_bool].mean()
        )

    return distillation_losses, distillation_metrics


def _scale_visual_delta(
    visual_delta: torch.Tensor, response_mask_bool: torch.Tensor, reward_scale: float
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Scale Visual Delta and collect metrics shared by standalone/additive modes."""
    assert visual_delta.shape == response_mask_bool.shape or visual_delta.shape[:-1] == response_mask_bool.shape
    scaled_visual_delta = visual_delta * reward_scale
    valid_delta = visual_delta[response_mask_bool]
    valid_scaled_delta = scaled_visual_delta[response_mask_bool]
    metrics = {
        "distillation/visual_delta_mean": Metric(AggregationType.MEAN, valid_delta.mean()),
        "distillation/visual_delta_abs_mean": Metric(AggregationType.MEAN, valid_delta.abs().mean()),
        "distillation/visual_delta_scaled_mean": Metric(AggregationType.MEAN, valid_scaled_delta.mean()),
        "distillation/visual_delta_scaled_abs_mean": Metric(AggregationType.MEAN, valid_scaled_delta.abs().mean()),
        "distillation/visual_delta_reward_scale": reward_scale,
        "distillation/visual_delta_positive_fraction": Metric(AggregationType.MEAN, (valid_delta > 0).float().mean()),
    }
    return scaled_visual_delta, metrics


def _extract_visual_delta(data: TensorDict, distillation_config: DistillationConfig) -> torch.Tensor:
    """Extract K Visual Delta columns packed after teacher top-k scores."""
    teacher_scores = no_padding_2_padding(data["teacher_logprobs"], data)
    topk = distillation_config.distillation_loss.topk
    assert topk is not None and teacher_scores.shape[-1] == 2 * topk
    return teacher_scores[..., topk:]


@register_distillation_loss(DistillationLossSettings(names=["visual_delta"], use_estimator=True))  # type: ignore[arg-type]
def compute_visual_delta_loss(
    config: ActorConfig,
    distillation_config: DistillationConfig,
    model_output: dict,
    data: TensorDict,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Use the teacher's full-vs-masked log-probability delta as token reward.

    ``data["teacher_logprobs"]`` carries the already-computed visual delta in
    this mode. Returning its negative is intentional: the shared policy-
    gradient path converts a distillation loss into an advantage with
    ``advantages = -distillation_losses``, yielding the desired positive
    advantage ``log p_full - log p_mask``.
    """
    del config, model_output
    visual_delta = no_padding_2_padding(data["teacher_logprobs"], data).squeeze(-1)
    if data["response_mask"].is_nested:
        response_mask_bool = data["response_mask"].bool().to_padded_tensor(False)
    else:
        response_mask_bool = data["response_mask"].bool()
    reward_scale = distillation_config.visual_delta.reward_scale
    scaled_visual_delta, metrics = _scale_visual_delta(visual_delta, response_mask_bool, reward_scale)
    return -scaled_visual_delta, metrics


@register_distillation_loss(
    DistillationLossSettings(
        names=["reverse_kl", "kl", "k1", "abs", "mse", "k2", "low_var_kl", "k3"], use_estimator=True
    )
)  # type: ignore[arg-type]
def compute_distillation_loss_reverse_kl_estimator(
    config: ActorConfig,
    distillation_config: DistillationConfig,
    model_output,
    data: TensorDict,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """
    Compute the distillation loss and related metrics using single-sample KL estimators.

    Uses the kl_penalty function from core_algos which supports various KL divergence
    estimators: "kl", "k1", "abs", "mse", "k2", "low_var_kl", "k3".
    ``reverse_kl`` is the descriptive alias for the sampled-token ``k1`` estimator.

    Returns:
    - distillation_losses: (bsz, resp_len)
    - distillation_metrics: Dictionary of metrics.
    """
    student_log_probs = no_padding_2_padding(model_output["log_probs"], data)
    teacher_scores = no_padding_2_padding(data["teacher_logprobs"], data)
    loss_config: DistillationLossConfig = distillation_config.distillation_loss
    if data["response_mask"].is_nested:
        response_mask_bool = data["response_mask"].bool().to_padded_tensor(False)
    else:
        response_mask_bool = data["response_mask"].bool()
    if distillation_config.visual_delta.enabled:
        assert loss_config.loss_mode == "reverse_kl" and teacher_scores.shape[-1] == 2
        teacher_log_probs = teacher_scores[..., 0]
        visual_delta = teacher_scores[..., 1]
    else:
        teacher_log_probs = teacher_scores.squeeze(-1)
    assert teacher_log_probs.shape == student_log_probs.shape == response_mask_bool.shape

    estimator = "k1" if loss_config.loss_mode == "reverse_kl" else loss_config.loss_mode
    distillation_losses = kl_penalty(
        logprob=student_log_probs,
        ref_logprob=teacher_log_probs,
        kl_penalty=estimator,
    )
    # Since k1 can be negative, log the mean absolute loss.
    metrics = {
        "distillation/abs_loss": Metric(AggregationType.MEAN, distillation_losses[response_mask_bool].abs().mean()),
    }
    if distillation_config.visual_delta.enabled:
        scaled_visual_delta, visual_delta_metrics = _scale_visual_delta(
            visual_delta, response_mask_bool, distillation_config.visual_delta.reward_scale
        )
        reverse_kl_losses = distillation_losses
        distillation_losses = reverse_kl_losses - scaled_visual_delta
        metrics.update(visual_delta_metrics)
        metrics["distillation/reverse_kl_loss_mean"] = Metric(
            AggregationType.MEAN, reverse_kl_losses[response_mask_bool].mean()
        )
        metrics["distillation/combined_advantage_mean"] = Metric(
            AggregationType.MEAN, (-distillation_losses[response_mask_bool]).mean()
        )
    return distillation_losses, metrics
