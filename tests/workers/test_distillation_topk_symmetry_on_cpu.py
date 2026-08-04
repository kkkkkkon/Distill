# Copyright 2026 Bytedance Ltd. and/or its affiliates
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
"""Regression guard for verl#6293.

The use_remove_padding=False branch of
FSDPEngineWithLMHead.prepare_model_outputs previously lacked the
distillation_use_topk handling that the use_remove_padding=True branch had,
so distillation outputs were silently dropped from model_output and the
downstream loss raised KeyError. This test invokes prepare_model_outputs on
a stub engine for both branches with distillation_use_topk=True and asserts
the distillation keys produced by logits_processor_func are propagated into
model_output as nested tensors in both cases.

``logprobs_from_logits`` is patched out: in CI environments where flash-attn
is installed, it dispatches to a Triton CrossEntropyLoss kernel that cannot
operate on CPU tensors. The substitute returns a dummy ``log_probs`` tensor
of the right shape, which is sufficient for this test — the contract under
test is the propagation of distillation keys, not the numerical correctness
of log-prob computation.
"""

import importlib
import os
import sys
import types

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from tensordict import TensorDict

from verl.trainer.distillation.fsdp.losses import compute_forward_kl_topk as compute_fsdp_forward_kl_topk
from verl.trainer.distillation.fsdp.losses import compute_mixed_kl_topk as compute_fsdp_mixed_kl_topk
from verl.trainer.distillation.fsdp.losses import compute_reverse_kl_topk as compute_fsdp_reverse_kl_topk
from verl.trainer.distillation.losses import compute_forward_kl_topk as collect_forward_kl_topk_metrics
from verl.utils import tensordict_utils as tu
from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.workers.config import DistillationLossConfig
from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

_VOCAB_SIZE = 8
_DISTILLATION_KEYS = ("distillation_losses", "student_mass", "overlap_count", "overlap_token_advantage")


def _make_engine_stub():
    """Bypass FSDPEngineWithLMHead.__init__; set only attributes that
    prepare_model_outputs touches in this test path (no SP, no fused kernels,
    no entropy)."""
    eng = object.__new__(FSDPEngineWithLMHead)
    eng.use_ulysses_sp = False

    class _EngineCfg:
        entropy_checkpointing = False

    eng.engine_config = _EngineCfg()
    return eng


def _make_logits_processor(keys):
    """Fake top-k distillation processor: returns one (1, total_nnz) tensor per key.

    The real processor (verl/trainer/distillation/losses.py) returns
    student_logits.shape[:2]; we mimic that contract.
    """

    def _proc(student_logits, data):
        n = student_logits.shape[1]
        return {k: torch.full((1, n), float(i + 1)) for i, k in enumerate(keys)}

    return _proc


@pytest.mark.parametrize("use_remove_padding", [True, False])
@pytest.mark.parametrize("distillation_only", [False, True])
def test_distillation_outputs_emitted_in_both_padding_modes(use_remove_padding, distillation_only):
    """distillation_use_topk=True must populate distillation outputs into
    model_output regardless of use_remove_padding. See verl#6293.

    When distillation_only=True, log_probs must be omitted (supervised top-k path)."""
    bsz = 2
    seq_lengths_list = [3, 2]
    seq_lengths = torch.tensor(seq_lengths_list, dtype=torch.int64)
    total_nnz = int(seq_lengths.sum())

    cu_seqlens = torch.cat([torch.tensor([0]), seq_lengths.cumsum(0)]).to(torch.int64)

    flat_input_ids = torch.randint(0, _VOCAB_SIZE, (total_nnz,))
    input_ids_nested = torch.nested.nested_tensor_from_jagged(flat_input_ids, offsets=cu_seqlens)

    input_ids_rmpad_rolled = torch.randint(0, _VOCAB_SIZE, (total_nnz,))

    class _Output:
        pass

    output = _Output()

    if use_remove_padding:
        # True branch: output.logits shape (1, total_nnz, V), squeeze(0) -> (total_nnz, V).
        output.logits = torch.randn(1, total_nnz, _VOCAB_SIZE)
        output_args = {
            "input_ids_rmpad_rolled": input_ids_rmpad_rolled,
            "temperature_rmpad": torch.ones(total_nnz),
        }
    else:
        # False branch: output.logits shape (bsz, max_seqlen, V).
        max_seqlen = max(seq_lengths_list)
        output.logits = torch.randn(bsz, max_seqlen, _VOCAB_SIZE)
        output_args = {
            "input_ids_rmpad_rolled": input_ids_rmpad_rolled,
            "temperature": torch.ones(bsz),
        }

    micro_batch = TensorDict({"input_ids": input_ids_nested}, batch_size=[])
    tu.assign_non_tensor(
        micro_batch,
        use_remove_padding=use_remove_padding,
        pad_mode=DatasetPadMode.NO_PADDING,
        use_fused_kernels=False,
        calculate_entropy=False,
        calculate_sum_pi_squared=False,
        distillation_use_topk=True,
        distillation_only=distillation_only,
        max_response_length=max(seq_lengths_list),
    )

    eng = _make_engine_stub()

    # Patch logprobs_from_logits because flash-attn's Triton CrossEntropyLoss
    # cannot operate on CPU tensors. The shape is what downstream code asserts
    # against (v.shape == log_probs.shape), and prepare_model_outputs reduces
    # both branches to a (total_nnz,) log_probs over the rmpad'ed logits.
    with patch(
        "verl.workers.engine.fsdp.transformer_impl.logprobs_from_logits",
        return_value=torch.zeros(total_nnz),
    ):
        model_output = FSDPEngineWithLMHead.prepare_model_outputs(
            eng,
            output=output,
            output_args=output_args,
            micro_batch=micro_batch,
            logits_processor_func=_make_logits_processor(_DISTILLATION_KEYS),
        )

    if distillation_only:
        assert "log_probs" not in model_output, (
            f"log_probs should be omitted when distillation_only=True "
            f"(use_remove_padding={use_remove_padding}); keys: {list(model_output.keys())}"
        )
    else:
        assert "log_probs" in model_output, (
            f"log_probs missing (use_remove_padding={use_remove_padding}); keys: {list(model_output.keys())}"
        )

    for k in _DISTILLATION_KEYS:
        assert k in model_output, (
            f"Distillation key '{k}' missing from model_output "
            f"(use_remove_padding={use_remove_padding}); "
            f"keys: {list(model_output.keys())}"
        )
        assert model_output[k].is_nested, (
            f"Expected '{k}' to be a nested tensor (use_remove_padding={use_remove_padding}); "
            f"got {type(model_output[k])}"
        )


def _nested_from_rows(rows):
    values = torch.tensor(rows)
    offsets = torch.tensor([0, len(rows)], dtype=torch.int64)
    return torch.nested.nested_tensor_from_jagged(values, offsets=offsets)


def _topk_kl_with_tail_reference(student_logits, teacher_topk_logprobs, teacher_topk_ids, min_log_prob=None):
    """Autograd reference for the K+1-class top-k KL implementations."""
    student_topk_logprobs = torch.gather(torch.log_softmax(student_logits, dim=-1), dim=-1, index=teacher_topk_ids)
    student_topk_probs = student_topk_logprobs.exp()
    teacher_topk_probs = teacher_topk_logprobs.exp()

    student_log_for_ratio = student_topk_logprobs
    teacher_log_for_ratio = teacher_topk_logprobs
    if min_log_prob is not None:
        student_log_for_ratio = student_log_for_ratio.clamp_min(min_log_prob)
        teacher_log_for_ratio = teacher_log_for_ratio.clamp_min(min_log_prob)

    forward_topk = (teacher_topk_probs * (teacher_log_for_ratio - student_log_for_ratio)).sum(dim=-1)
    reverse_topk = (student_topk_probs * (student_log_for_ratio - teacher_log_for_ratio)).sum(dim=-1)

    student_tail = (1.0 - student_topk_probs.sum(dim=-1)).clamp(min=1e-8, max=1.0)
    teacher_tail = (1.0 - teacher_topk_probs.sum(dim=-1)).clamp(min=1e-8, max=1.0)
    forward_tail = teacher_tail * (teacher_tail.log() - student_tail.log())
    reverse_tail = student_tail * (student_tail.log() - teacher_tail.log())
    return forward_topk + forward_tail, reverse_topk + reverse_tail


def test_forward_kl_topk_emits_overlap_metrics():
    logits = torch.tensor(
        [
            [0.0, 9.0, 8.0, 1.0, 0.0, 0.0],
            [8.0, 7.0, 0.0, 0.0, 9.0, 0.0],
            [9.0, 8.0, 7.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    ).unsqueeze(0)
    teacher_ids = _nested_from_rows([[1, 2], [4, 5], [3, 4]]).to(torch.int64)
    teacher_logprobs = _nested_from_rows(
        [
            [torch.log(torch.tensor(0.7)), torch.log(torch.tensor(0.2))],
            [torch.log(torch.tensor(0.6)), torch.log(torch.tensor(0.3))],
            [torch.log(torch.tensor(0.5)), torch.log(torch.tensor(0.4))],
        ]
    ).to(torch.float32)
    config = SimpleNamespace(distillation_loss=SimpleNamespace(log_prob_min_clamp=None))

    output = compute_fsdp_forward_kl_topk(
        student_logits=logits,
        teacher_topk_log_probs=teacher_logprobs,
        teacher_topk_ids=teacher_ids,
        config=config,
        data_format="thd",
    )

    torch.testing.assert_close(output["overlap_count"], torch.tensor([[2, 1, 0]]))

    student_log_probs = torch.log_softmax(logits, dim=-1)
    gathered_student = torch.gather(student_log_probs, dim=-1, index=teacher_ids.values().unsqueeze(0))
    teacher_log_probs = teacher_logprobs.values().unsqueeze(0)
    token_adv = -(teacher_log_probs.exp() * (teacher_log_probs - gathered_student))
    expected_ota = torch.tensor(
        [[token_adv[0, 0].mean(), token_adv[0, 1, 0], 0.0]],
        dtype=output["overlap_token_advantage"].dtype,
    )
    torch.testing.assert_close(output["overlap_token_advantage"], expected_ota)


@pytest.mark.parametrize("use_chunked_topk", [False, True])
def test_mixed_kl_topk_is_equal_forward_reverse_mix(use_chunked_topk):
    alpha = 0.5
    student_logits = torch.tensor(
        [[[1.2, -0.4, 0.7, 2.1], [0.1, 1.5, -0.8, 0.3]]], dtype=torch.float32, requires_grad=True
    )
    teacher_logits = torch.tensor([[[0.3, 1.1, -0.2, 0.8], [1.7, -0.5, 0.4, 0.2]]], dtype=torch.float32)
    teacher_logprobs = torch.log_softmax(teacher_logits, dim=-1)
    teacher_topk_logprobs, teacher_ids = torch.topk(teacher_logprobs, k=2, dim=-1)
    nested_teacher_ids = _nested_from_rows(teacher_ids.squeeze(0).tolist()).to(torch.int64)
    nested_teacher_logprobs = _nested_from_rows(teacher_topk_logprobs.squeeze(0).tolist()).to(torch.float32)
    config = SimpleNamespace(
        distillation_loss=SimpleNamespace(
            log_prob_min_clamp=None,
            mixed_kl_alpha=alpha,
            use_chunked_topk=use_chunked_topk,
        )
    )

    output = compute_fsdp_mixed_kl_topk(
        student_logits=student_logits,
        teacher_topk_log_probs=nested_teacher_logprobs,
        teacher_topk_ids=nested_teacher_ids,
        config=config,
        data_format="thd",
    )
    output["distillation_losses"].sum().backward()
    actual_grad = student_logits.grad.detach().clone()

    reference_logits = student_logits.detach().clone().requires_grad_(True)
    forward_kl, reverse_kl = _topk_kl_with_tail_reference(reference_logits, teacher_topk_logprobs, teacher_ids)
    expected = alpha * forward_kl + (1.0 - alpha) * reverse_kl
    expected.sum().backward()

    torch.testing.assert_close(output["distillation_losses"], expected)
    torch.testing.assert_close(actual_grad, reference_logits.grad)


@pytest.mark.parametrize("use_chunked_topk", [False, True])
def test_reverse_kl_topk_matches_reference(use_chunked_topk):
    student_logits = torch.tensor(
        [[[1.2, -0.4, 0.7, 2.1], [0.1, 1.5, -0.8, 0.3]]], dtype=torch.float32, requires_grad=True
    )
    teacher_logits = torch.tensor([[[0.3, 1.1, -0.2, 0.8], [1.7, -0.5, 0.4, 0.2]]], dtype=torch.float32)
    teacher_logprobs = torch.log_softmax(teacher_logits, dim=-1)
    teacher_topk_logprobs, teacher_ids = torch.topk(teacher_logprobs, k=2, dim=-1)
    nested_teacher_ids = _nested_from_rows(teacher_ids.squeeze(0).tolist()).to(torch.int64)
    nested_teacher_logprobs = _nested_from_rows(teacher_topk_logprobs.squeeze(0).tolist()).to(torch.float32)
    config = SimpleNamespace(
        distillation_loss=SimpleNamespace(
            log_prob_min_clamp=None,
            use_chunked_topk=use_chunked_topk,
        )
    )

    output = compute_fsdp_reverse_kl_topk(
        student_logits=student_logits,
        teacher_topk_log_probs=nested_teacher_logprobs,
        teacher_topk_ids=nested_teacher_ids,
        config=config,
        data_format="thd",
    )
    output["distillation_losses"].sum().backward()
    actual_grad = student_logits.grad.detach().clone()

    reference_logits = student_logits.detach().clone().requires_grad_(True)
    _, expected = _topk_kl_with_tail_reference(reference_logits, teacher_topk_logprobs, teacher_ids)
    expected.sum().backward()

    torch.testing.assert_close(output["distillation_losses"], expected)
    torch.testing.assert_close(actual_grad, reference_logits.grad)


def test_reverse_kl_topk_penalizes_probability_escaping_into_tail():
    # Teacher puts 99.8% mass on its top-2, while the student puts only 38%
    # there. The collapsed OTHER term must account for the remaining 62%.
    student_probs = torch.tensor([0.19, 0.19, 0.62])
    teacher_topk_probs = torch.tensor([0.6, 0.398])
    teacher_ids = torch.tensor([[[0, 1]]])
    student_logits = student_probs.log().reshape(1, 1, -1)
    nested_teacher_ids = _nested_from_rows(teacher_ids.squeeze(0).tolist()).to(torch.int64)
    nested_teacher_logprobs = _nested_from_rows([teacher_topk_probs.log().tolist()]).to(torch.float32)
    config = SimpleNamespace(distillation_loss=SimpleNamespace(log_prob_min_clamp=None, use_chunked_topk=False))

    output = compute_fsdp_reverse_kl_topk(
        student_logits=student_logits,
        teacher_topk_log_probs=nested_teacher_logprobs,
        teacher_topk_ids=nested_teacher_ids,
        config=config,
        data_format="thd",
    )

    student_tail = torch.tensor(0.62)
    teacher_tail = torch.tensor(0.002)
    expected_tail = student_tail * (student_tail.log() - teacher_tail.log())
    expected_topk = (student_probs[:2] * (student_probs[:2].log() - teacher_topk_probs.log())).sum()
    torch.testing.assert_close(output["distillation_losses"], (expected_topk + expected_tail).reshape(1, 1))
    assert expected_tail > 3.5


def test_reverse_kl_modes_select_the_intended_optimization_path():
    policy_gradient_config = DistillationLossConfig(loss_mode="reverse_kl", use_policy_gradient=True)
    assert policy_gradient_config.loss_settings.use_estimator
    assert not policy_gradient_config.loss_settings.use_topk

    direct_backprop_config = DistillationLossConfig(loss_mode="reverse_kl_topk", use_policy_gradient=False)
    assert direct_backprop_config.loss_settings.use_topk
    assert not direct_backprop_config.loss_settings.use_estimator

    with pytest.raises(ValueError, match="Directly backpropagating reverse_kl loss is incorrect"):
        DistillationLossConfig(loss_mode="reverse_kl", use_policy_gradient=False)


@pytest.mark.parametrize("mixed_kl_alpha", [None, 0.0, 0.5])
@pytest.mark.parametrize("log_prob_min_clamp", [None, -2.0])
def test_megatron_reverse_and_mixed_kl_autograd_match_reference(log_prob_min_clamp, mixed_kl_alpha):
    student_logits = torch.tensor(
        [[[1.2, -2.4, 0.7, 2.1], [0.1, 1.5, -2.8, 0.3]]], dtype=torch.float32, requires_grad=True
    )
    teacher_logits = torch.tensor([[[0.3, 1.1, -2.2, 0.8], [1.7, -2.5, 0.4, 0.2]]], dtype=torch.float32)
    teacher_logprobs = torch.log_softmax(teacher_logits, dim=-1)
    teacher_topk_logprobs, teacher_ids = torch.topk(teacher_logprobs, k=2, dim=-1)

    fake_parallel_state = types.ModuleType("megatron.core.parallel_state")
    fake_parallel_state.get_tensor_model_parallel_group = lambda: None
    fake_parallel_state.get_tensor_model_parallel_rank = lambda: 0
    fake_parallel_state.get_tensor_model_parallel_world_size = lambda: 1
    fake_tp_utils = types.ModuleType("megatron.core.tensor_parallel.utils")

    class FakeVocabUtility:
        @staticmethod
        def vocab_range_from_per_partition_vocab_size(partition_vocab_size, rank, world_size):
            return 0, partition_vocab_size

    fake_tp_utils.VocabUtility = FakeVocabUtility
    fake_mcore_util = types.ModuleType("verl.models.mcore.util")
    fake_mcore_util.preprocess_bshd_engine = lambda *args, **kwargs: args
    fake_mcore_util.preprocess_thd_engine = lambda *args, **kwargs: args
    fake_modules = {
        "megatron": types.ModuleType("megatron"),
        "megatron.core": types.ModuleType("megatron.core"),
        "megatron.core.parallel_state": fake_parallel_state,
        "megatron.core.tensor_parallel": types.ModuleType("megatron.core.tensor_parallel"),
        "megatron.core.tensor_parallel.utils": fake_tp_utils,
        "verl.models.mcore.util": fake_mcore_util,
    }

    def fake_all_gather(outputs, value, group=None):
        outputs[0].copy_(value)

    with patch.dict(sys.modules, fake_modules):
        megatron_losses = importlib.import_module("verl.trainer.distillation.megatron.losses")
        with (
            patch.object(
                megatron_losses,
                "vocab_parallel_log_softmax",
                side_effect=lambda logits: torch.log_softmax(logits, dim=-1),
            ),
            patch("torch.distributed.all_reduce"),
            patch("torch.distributed.all_gather", side_effect=fake_all_gather),
        ):
            actual = megatron_losses._VocabParallelKLDivergence.apply(
                student_logits,
                teacher_topk_logprobs,
                teacher_ids,
                log_prob_min_clamp,
                mixed_kl_alpha,
            )[0]
            actual.sum().backward()
    actual_grad = student_logits.grad.detach().clone()

    reference_logits = student_logits.detach().clone().requires_grad_(True)
    forward_kl, reverse_kl = _topk_kl_with_tail_reference(
        reference_logits, teacher_topk_logprobs, teacher_ids, log_prob_min_clamp
    )
    expected = (
        forward_kl if mixed_kl_alpha is None else mixed_kl_alpha * forward_kl + (1.0 - mixed_kl_alpha) * reverse_kl
    )
    expected.sum().backward()

    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_grad, reference_logits.grad)


def test_forward_kl_topk_metric_aggregation_for_overlap_outputs():
    data = TensorDict(
        {
            "prompts": torch.tensor([[101]]),
            "responses": torch.tensor([[11, 12, 0]]),
            "attention_mask": torch.tensor([[1, 1, 1, 0]]),
            "response_mask": torch.tensor([[1, 1, 0]], dtype=torch.bool),
        },
        batch_size=[1],
    )
    model_output = {
        "distillation_losses": torch.tensor([0.1, 0.2, 0.3]),
        "student_mass": torch.tensor([0.9, 0.8, 0.7]),
        "teacher_mass": torch.tensor([0.95, 0.85, 0.75]),
        "overlap_count": torch.tensor([2, 1, 0]),
        "overlap_token_advantage": torch.tensor([-0.2, -0.4, 0.0]),
    }
    distillation_config = SimpleNamespace(distillation_loss=SimpleNamespace(topk=2))

    _, metrics = collect_forward_kl_topk_metrics(
        config=SimpleNamespace(),
        distillation_config=distillation_config,
        model_output=model_output,
        data=data,
    )

    assert metrics["distillation/overlap_ratio"] == pytest.approx(0.75)
    assert metrics["distillation/overlap_token_advantage"] == pytest.approx(-0.3)
