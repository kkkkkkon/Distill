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


import torch

from verl.models.mcore.util import (
    preprocess_bshd_engine,
    preprocess_thd_engine,
)
from verl.workers.config import DistillationConfig, DistillationLossConfig


def vocab_parallel_log_softmax(
    vp_logits: torch.Tensor,
) -> torch.Tensor:
    """
    1. Converts logits to float (in calculate_logits_max)
    2. Finds max logit across all partitions
    3. Shifts logits by the max for stability
    4. Exponentiates the shifted logits
    5. Computes the sum of exponentiated shifted logits across all partitions
    """
    from megatron.core.fusions.fused_cross_entropy import calculate_logits_max
    from megatron.core.parallel_state import get_tensor_model_parallel_group

    # seq_len, batch_size, top_k = target_topk_logps.size()
    vp_logits, logits_max = calculate_logits_max(vp_logits)

    torch.distributed.all_reduce(logits_max, op=torch.distributed.ReduceOp.MAX, group=get_tensor_model_parallel_group())

    vp_logits = vp_logits - logits_max.unsqueeze(dim=-1)
    exp_logits = vp_logits.exp()
    sum_exp_logits = exp_logits.sum(dim=-1)

    torch.distributed.all_reduce(
        sum_exp_logits,
        op=torch.distributed.ReduceOp.SUM,
        group=get_tensor_model_parallel_group(),
    )
    log_sum_exp_logits = sum_exp_logits.log()
    return vp_logits - log_sum_exp_logits.unsqueeze(dim=-1)


class _VocabParallelKLDivergence(torch.autograd.Function):
    """
    Adapted from:
      https://github.com/verl-project/verl-recipe/blob/ccdb8d140dfc540761a9b209b854dbd2c0011e7e/gkd/megatron/megatron_kl_loss.py.
    """

    @staticmethod
    def forward(
        ctx,
        vp_logits: torch.Tensor,
        target_topk_logps: torch.Tensor,
        target_topk_indices: torch.Tensor,
        log_prob_min_clamp: float | None,
        mixed_kl_alpha: float | None,
    ):
        """
        NOTE:
          - `target_topk_*` (indices/logprobs) are in *global vocab* coordinates.
          - `vp_logits` are the *local shard* of the vocab-parallel logits on this TP rank.
          This function masks out target top-k entries that do not belong to the local shard.
        """
        from megatron.core.parallel_state import (
            get_tensor_model_parallel_group,
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )
        from megatron.core.tensor_parallel.utils import VocabUtility

        # Compute softmax over vocab-parallel logits
        vp_source_logps = vocab_parallel_log_softmax(vp_logits).float()
        vp_source_probs = torch.exp(vp_source_logps)

        # Find the vocab range owned by this partition
        rank = get_tensor_model_parallel_rank()
        world_size = get_tensor_model_parallel_world_size()
        partition_vocab_size = vp_logits.size(-1)
        vocab_start_index, vocab_end_index = VocabUtility.vocab_range_from_per_partition_vocab_size(
            partition_vocab_size, rank, world_size
        )

        target_topk_indices_global = target_topk_indices.clone()

        # Which target top-k indices fall into this partition's vocab range?
        topk_indices_in_vocab_mask = (target_topk_indices >= vocab_start_index) & (
            target_topk_indices < vocab_end_index
        )

        # Convert global indices -> local indices for this shard. For indices
        # not on this shard, use index 0 as a dummy and mask it out later.
        target_topk_indices = target_topk_indices.clone()
        target_topk_logps = target_topk_logps.clone().float()
        target_topk_indices = target_topk_indices - vocab_start_index
        target_topk_indices[~topk_indices_in_vocab_mask] = 0

        # Preserve the original teacher probabilities as KL weights. Clamping
        # only the values in log-ratios keeps top-k and tail masses consistent.
        target_topk_probs = target_topk_logps.exp()
        target_topk_mass = target_topk_probs.sum(dim=-1)
        target_log_for_ratio = target_topk_logps
        if log_prob_min_clamp is not None:
            target_log_for_ratio = target_log_for_ratio.clamp_min(log_prob_min_clamp)
        target_topk_probs[~topk_indices_in_vocab_mask] = 0
        target_log_for_ratio[~topk_indices_in_vocab_mask] = 0

        # Gather source log probabilities at the target top-k indices (local indices)
        topk = target_topk_indices.size(-1)
        vp_source_logps_2d = vp_source_logps.view(-1, partition_vocab_size)  # (b*s, vocab_shard)
        arange_1d = torch.arange(start=0, end=vp_source_logps_2d.size(0), device=vp_source_logps_2d.device)  # (b*s,)
        vp_source_topk_logps_2d = vp_source_logps_2d[
            arange_1d.unsqueeze(-1), target_topk_indices.view(-1, topk)
        ]  # (b*s, topk)
        vp_source_topk_logps = vp_source_topk_logps_2d.view(target_topk_indices.shape)  # (b, s, topk)

        # Student probabilities also remain unclamped KL weights. The active
        # mask only controls derivatives through clamped student log-ratios.
        vp_source_topk_probs = vp_source_topk_logps.exp() * topk_indices_in_vocab_mask
        student_log_for_ratio = vp_source_topk_logps
        active_mask = topk_indices_in_vocab_mask
        if log_prob_min_clamp is not None:
            active_mask = active_mask & (vp_source_topk_logps > log_prob_min_clamp)
            student_log_for_ratio = student_log_for_ratio.clamp_min(log_prob_min_clamp)

        target_active_probs = target_topk_probs * active_mask
        target_active_mass = target_active_probs.sum(dim=-1)
        if log_prob_min_clamp is not None:
            torch.distributed.all_reduce(
                target_active_mass, op=torch.distributed.ReduceOp.SUM, group=get_tensor_model_parallel_group()
            )
        else:
            target_active_mass = target_topk_mass

        # Out-of-shard entries contribute nothing to this rank's partial sums.
        student_log_for_ratio[~topk_indices_in_vocab_mask] = 0

        # Forward KL: KL(P || Q), where P is the teacher and Q is the student.
        per_token_forward_topk_kl = torch.sum(
            target_topk_probs * (target_log_for_ratio - student_log_for_ratio),
            dim=-1,
        )
        torch.distributed.all_reduce(
            per_token_forward_topk_kl,
            op=torch.distributed.ReduceOp.SUM,
            group=get_tensor_model_parallel_group(),
        )

        # The student top-k mass is a global sum across vocabulary shards.
        per_token_topk_mass = vp_source_topk_probs.sum(dim=-1)
        torch.distributed.all_reduce(
            per_token_topk_mass,
            op=torch.distributed.ReduceOp.SUM,
            group=get_tensor_model_parallel_group(),
        )

        # Collapse all tokens outside teacher top-k into one OTHER category.
        # The same 1e-8 residual clamp is used by the FSDP reference path.
        tail_eps = 1e-8
        source_tail_residual = 1.0 - per_token_topk_mass
        source_tail = source_tail_residual.clamp(min=tail_eps, max=1.0)
        target_tail = (1.0 - target_topk_mass).clamp(min=tail_eps, max=1.0)
        source_tail_log = source_tail.log()
        target_tail_log = target_tail.log()
        per_token_forward_tail_kl = target_tail * (target_tail_log - source_tail_log)
        per_token_forward_kl = per_token_forward_topk_kl + per_token_forward_tail_kl

        # Tail gradients flow only while the residual is inside clamp bounds.
        source_tail_active = (source_tail_residual > tail_eps) & (source_tail_residual < 1.0)
        forward_tail_scale = source_tail_active * (target_tail / source_tail)

        if mixed_kl_alpha is None:
            per_token_kl_loss = per_token_forward_kl
            reverse_gradient_terms = torch.zeros_like(vp_source_topk_probs)
            reverse_gradient_sum = torch.zeros_like(per_token_forward_kl)
            reverse_tail_slope = torch.zeros_like(per_token_forward_kl)
        else:
            # Reverse KL on the same K+1 categories: KL(Q || P).
            reverse_log_ratio = student_log_for_ratio - target_log_for_ratio
            per_token_reverse_topk_kl = torch.sum(
                vp_source_topk_probs * reverse_log_ratio,
                dim=-1,
            )
            torch.distributed.all_reduce(
                per_token_reverse_topk_kl,
                op=torch.distributed.ReduceOp.SUM,
                group=get_tensor_model_parallel_group(),
            )
            per_token_reverse_tail_kl = source_tail * (source_tail_log - target_tail_log)
            per_token_reverse_kl = per_token_reverse_topk_kl + per_token_reverse_tail_kl
            per_token_kl_loss = mixed_kl_alpha * per_token_forward_kl + (1.0 - mixed_kl_alpha) * per_token_reverse_kl

            # The probability weights remain differentiable even when a
            # selected log-ratio is clamped; only d(clamp(log p_i))/dz is
            # gated by active_mask.
            reverse_gradient_terms = vp_source_topk_probs * (
                reverse_log_ratio + active_mask.to(reverse_log_ratio.dtype)
            )
            reverse_gradient_sum = reverse_gradient_terms.sum(dim=-1)
            torch.distributed.all_reduce(
                reverse_gradient_sum,
                op=torch.distributed.ReduceOp.SUM,
                group=get_tensor_model_parallel_group(),
            )
            reverse_tail_slope = source_tail_active * (source_tail_log - target_tail_log + 1.0)

        ctx.save_for_backward(
            vp_source_probs,
            vp_source_topk_probs,
            target_topk_probs,
            target_topk_indices,
            active_mask,
            target_active_mass,
            reverse_gradient_terms,
            reverse_gradient_sum,
            per_token_topk_mass,
            forward_tail_scale,
            reverse_tail_slope,
        )
        ctx.mixed_kl_alpha = mixed_kl_alpha

        # Compute the student's global top-k ids from per-rank vocab-shard candidates.
        local_topk = min(topk, partition_vocab_size)
        local_student_topk_logps, local_student_topk_ids = torch.topk(vp_source_logps, k=local_topk, dim=-1)
        local_student_topk_ids = local_student_topk_ids + vocab_start_index
        gathered_student_topk_logps = [torch.empty_like(local_student_topk_logps) for _ in range(world_size)]
        gathered_student_topk_ids = [torch.empty_like(local_student_topk_ids) for _ in range(world_size)]
        torch.distributed.all_gather(
            gathered_student_topk_logps, local_student_topk_logps, group=get_tensor_model_parallel_group()
        )
        torch.distributed.all_gather(
            gathered_student_topk_ids, local_student_topk_ids, group=get_tensor_model_parallel_group()
        )
        student_topk_logps = torch.cat(gathered_student_topk_logps, dim=-1)
        student_topk_ids = torch.cat(gathered_student_topk_ids, dim=-1)
        _, student_topk_positions = torch.topk(student_topk_logps, k=topk, dim=-1)
        student_topk_ids = torch.gather(student_topk_ids, dim=-1, index=student_topk_positions)

        per_target_token_kl = target_topk_probs * (target_log_for_ratio - student_log_for_ratio)
        torch.distributed.all_reduce(
            per_target_token_kl,
            op=torch.distributed.ReduceOp.SUM,
            group=get_tensor_model_parallel_group(),
        )

        # Diagnostics for tracking teacher/student top-k overlap in OPD, following
        # "Rethinking On-Policy Distillation of Large Language Models" (arXiv:2604.13016).
        overlap_mask = (target_topk_indices_global.unsqueeze(-1) == student_topk_ids.unsqueeze(-2)).any(dim=-1)
        overlap_count = overlap_mask.sum(dim=-1)
        overlap_token_advantage_sum = (-per_target_token_kl * overlap_mask).sum(dim=-1)
        overlap_token_advantage = overlap_token_advantage_sum / overlap_count.clamp_min(1)
        overlap_token_advantage = torch.where(
            overlap_count > 0, overlap_token_advantage, torch.zeros_like(overlap_token_advantage)
        )

        per_token_topk_mass = per_token_topk_mass.detach()
        target_topk_mass = target_topk_mass.detach()
        overlap_count = overlap_count.detach()
        overlap_token_advantage = overlap_token_advantage.detach()
        ctx.mark_non_differentiable(per_token_topk_mass, target_topk_mass, overlap_count, overlap_token_advantage)

        return per_token_kl_loss, per_token_topk_mass, target_topk_mass, overlap_count, overlap_token_advantage

    @staticmethod
    def backward(
        ctx,
        grad_loss: torch.Tensor,
        grad_source_mass: torch.Tensor,
        grad_target_mass: torch.Tensor,
        grad_overlap_count: torch.Tensor,
        grad_overlap_token_advantage: torch.Tensor,
    ):
        """
        Backprop for K+1-class forward or mixed KL, where the final class
        collapses all vocabulary entries outside the teacher top-k set:
            forward = sum_{i in S} q_i * (log q_i - clamp(log p_i))
                      + q_tail * (log q_tail - log p_tail)
            reverse = sum_{i in S} p_i * (clamp(log p_i) - log q_i)
                      + p_tail * (log p_tail - log q_tail)
            mixed = alpha * forward + (1 - alpha) * reverse

        where:
          - S are the provided target top-k indices (global top-k, then masked per shard)
          - q_i are target (teacher) probabilities at those indices
          - p_i are source (student) probabilities at those indices
          - clamp(log p_i) is applied when `log_prob_min_clamp` is set

        Let A be the subset of S that are (1) on this shard and (2) not clamped
        (i.e., log p_i > log_prob_min_clamp when clamping is enabled).
        Define m_A = sum_{i in A} q_i (aggregated across TP ranks).

        The reverse-KL gradient additionally accounts for the dependence of every
        selected student probability on the full-vocabulary softmax normalizer.
        """
        (
            vp_source_probs,
            vp_source_topk_probs,
            target_topk_probs,
            target_topk_indices,
            active_mask,
            target_active_mass,
            reverse_gradient_terms,
            reverse_gradient_sum,
            source_topk_mass,
            forward_tail_scale,
            reverse_tail_slope,
        ) = ctx.saved_tensors
        mixed_kl_alpha = ctx.mixed_kl_alpha
        forward_weight = 1.0 if mixed_kl_alpha is None else mixed_kl_alpha
        reverse_weight = 0.0 if mixed_kl_alpha is None else 1.0 - mixed_kl_alpha

        # The dense terms apply to every local vocabulary entry. For the tail,
        # d p_tail / d z_j = p_j * (p_topk - 1[j in S]).
        forward_dense_scale = target_active_mass - forward_tail_scale * source_topk_mass
        grad_input = forward_weight * vp_source_probs * forward_dense_scale.unsqueeze(-1)
        if reverse_weight:
            reverse_dense_scale = -reverse_gradient_sum + reverse_tail_slope * source_topk_mass
            grad_input += reverse_weight * vp_source_probs * reverse_dense_scale.unsqueeze(-1)

        topk = target_topk_indices.size(-1)
        grad_input_2d = grad_input.view(-1, grad_input.size(-1))
        target_topk_probs_flat = target_topk_probs.view(-1, topk)  # (b*s, topk)
        target_topk_indices_flat = target_topk_indices.view(-1, topk)  # (b*s, topk)

        # Subtract q_j for active entries (i.e., j in A), accumulating repeats via scatter_add_.
        # Index 0 is used as a dummy for top-k entries not on this shard (their q is zeroed by mask),
        # but index 0 may also be a real token index; scatter_add_ correctly accumulates duplicates.
        forward_terms = target_topk_probs_flat * active_mask.view(-1, topk).to(grad_input_2d.dtype)
        source_topk_probs_flat = vp_source_topk_probs.view(-1, topk)
        forward_tail_terms = forward_tail_scale.unsqueeze(-1).expand_as(vp_source_topk_probs).reshape(-1, topk)
        scatter_terms = forward_weight * (-forward_terms + source_topk_probs_flat * forward_tail_terms)
        if reverse_weight:
            reverse_tail_terms = reverse_tail_slope.unsqueeze(-1).expand_as(vp_source_topk_probs).reshape(-1, topk)
            scatter_terms += reverse_weight * (
                reverse_gradient_terms.view(-1, topk) - source_topk_probs_flat * reverse_tail_terms
            )
        grad_input_2d.scatter_add_(dim=1, index=target_topk_indices_flat, src=scatter_terms)

        grad_input.mul_(grad_loss.unsqueeze(dim=-1))
        return grad_input, None, None, None, None


def _compute_topk_kl(
    student_logits: torch.Tensor,
    teacher_topk_log_probs: torch.Tensor,
    teacher_topk_ids: torch.Tensor,
    config: DistillationConfig,
    data_format: str,
    mixed_kl_alpha: float | None,
) -> dict[str, torch.Tensor]:
    """Compute forward or mixed KL over teacher top-k plus OTHER.

    Args:
        student_logits: (bsz, seqlen/cp_size, vocab_size/tp_size).
        teacher_topk_log_probs: (bsz, seqlen, topk).
        teacher_topk_ids: (bsz, seqlen, topk).
        data_format: "thd" or "bshd", models not support THD format, e.g GPT-OSS, Qwen3.5

    Returns:
    - distillation_losses: (bsz, seqlen/cp_size)
    - student_mass: (bsz, seqlen/cp_size)
    - teacher_mass: (bsz, seqlen/cp_size)
    """
    assert teacher_topk_log_probs.is_nested and teacher_topk_ids.is_nested

    # 1. split across cp groups (bsz, seqlen, topk) => (bsz, seqlen/cp_size, topk)
    if data_format == "thd":
        teacher_topk_log_probs_cp_split, *_ = preprocess_thd_engine(teacher_topk_log_probs, pre_process=True)
        teacher_topk_ids_cp_split, *_ = preprocess_thd_engine(teacher_topk_ids, pre_process=True)
    else:
        teacher_topk_log_probs_cp_split, *_ = preprocess_bshd_engine(teacher_topk_log_probs, pre_process=True)
        teacher_topk_ids_cp_split, *_ = preprocess_bshd_engine(teacher_topk_ids, pre_process=True)
    assert teacher_topk_log_probs_cp_split.shape[:2] == teacher_topk_ids_cp_split.shape[:2] == student_logits.shape[:2]

    # 2. compute token-wise KL divergence across tp groups
    distillation_loss_config: DistillationLossConfig = config.distillation_loss
    distillation_losses, student_mass, teacher_mass, overlap_count, overlap_token_advantage = (
        _VocabParallelKLDivergence.apply(
            student_logits,
            teacher_topk_log_probs_cp_split,
            teacher_topk_ids_cp_split,
            distillation_loss_config.log_prob_min_clamp,
            mixed_kl_alpha,
        )
    )

    return {
        "distillation_losses": distillation_losses,
        "student_mass": student_mass,
        "teacher_mass": teacher_mass,
        "overlap_count": overlap_count,
        "overlap_token_advantage": overlap_token_advantage,
    }


def compute_forward_kl_topk(
    student_logits: torch.Tensor,
    teacher_topk_log_probs: torch.Tensor,
    teacher_topk_ids: torch.Tensor,
    config: DistillationConfig,
    data_format: str,
) -> dict[str, torch.Tensor]:
    """Compute forward KL on teacher top-k plus a collapsed OTHER category."""
    return _compute_topk_kl(
        student_logits=student_logits,
        teacher_topk_log_probs=teacher_topk_log_probs,
        teacher_topk_ids=teacher_topk_ids,
        config=config,
        data_format=data_format,
        mixed_kl_alpha=None,
    )


def compute_mixed_kl_topk(
    student_logits: torch.Tensor,
    teacher_topk_log_probs: torch.Tensor,
    teacher_topk_ids: torch.Tensor,
    config: DistillationConfig,
    data_format: str,
) -> dict[str, torch.Tensor]:
    """Mix forward and reverse KL on teacher top-k plus OTHER."""
    return _compute_topk_kl(
        student_logits=student_logits,
        teacher_topk_log_probs=teacher_topk_log_probs,
        teacher_topk_ids=teacher_topk_ids,
        config=config,
        data_format=data_format,
        mixed_kl_alpha=config.distillation_loss.mixed_kl_alpha,
    )


def compute_reverse_kl_topk(
    student_logits: torch.Tensor,
    teacher_topk_log_probs: torch.Tensor,
    teacher_topk_ids: torch.Tensor,
    config: DistillationConfig,
    data_format: str,
) -> dict[str, torch.Tensor]:
    """Compute reverse KL on teacher top-k plus a collapsed OTHER category."""
    return _compute_topk_kl(
        student_logits=student_logits,
        teacher_topk_log_probs=teacher_topk_log_probs,
        teacher_topk_ids=teacher_topk_ids,
        config=config,
        data_format=data_format,
        mixed_kl_alpha=0.0,
    )
