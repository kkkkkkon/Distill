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

import asyncio
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from PIL import Image
from tensordict import TensorDict

from verl.experimental.teacher_loop.teacher_manager import (
    AsyncTeacherLLMServerManager,
    _mask_image_patches,
)
from verl.trainer.distillation.losses import (
    _apply_visual_delta_to_teacher_topk,
    compute_forward_kl_topk,
    compute_topk_loss,
    compute_visual_delta_loss,
    is_distillation_only,
)
from verl.utils.config import omega_conf_to_dataclass
from verl.workers.config import (
    DistillationConfig,
    DistillationLossConfig,
    DistillationTeacherModelConfig,
    RolloutConfig,
    VisualDeltaConfig,
)
from verl.workers.rollout.vllm_rollout.targeted_prompt_logprobs import (
    TARGET_PROMPT_LOGPROBS_KEY,
    compute_target_logprobs,
    enable_targeted_prompt_logprobs,
)


def test_patch_mask_is_exact_deterministic_and_does_not_mutate_input():
    image = Image.new("RGB", (28, 28), color=(255, 255, 255))
    config = VisualDeltaConfig(enabled=True, mask_ratio=0.5, patch_size=14, mask_fill_value=0, seed=7)

    masked = _mask_image_patches(image, config)
    masked_again = _mask_image_patches(image, config)

    original_pixels = np.asarray(image)
    masked_pixels = np.asarray(masked)
    assert np.all(original_pixels == 255)
    assert np.array_equal(masked_pixels, np.asarray(masked_again))
    # A 28x28 image contains four 14x14 patches; exactly two are masked.
    assert np.count_nonzero(masked_pixels == 0) == 2 * 14 * 14 * 3


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"mask_ratio": 1.1}, "mask_ratio"),
        ({"reward_scale": -0.1}, "reward_scale"),
        ({"patch_size": 0}, "patch_size"),
        ({"mask_fill_value": 256}, "mask_fill_value"),
    ],
)
def test_visual_delta_config_rejects_invalid_mask_settings(kwargs, message):
    with pytest.raises(ValueError, match=message):
        VisualDeltaConfig(**kwargs)


def test_visual_delta_loss_requires_policy_gradient():
    with pytest.raises(ValueError, match="requires use_policy_gradient=True"):
        DistillationLossConfig(loss_mode="visual_delta", use_policy_gradient=False)


def test_visual_delta_defaults_are_present_in_distillation_yaml():
    config = OmegaConf.load("verl/trainer/config/distillation/distillation.yaml")
    assert not config.visual_delta.enabled
    assert config.visual_delta.reward_scale == pytest.approx(1.0)
    assert config.visual_delta.mask_ratio == pytest.approx(0.7)
    assert config.visual_delta.patch_size == 14


def test_visual_delta_hydra_overrides_support_supervised_topk_correction():
    with initialize_config_dir(config_dir=os.path.abspath("verl/trainer/config"), version_base=None):
        config = compose(
            config_name="ppo_trainer",
            overrides=[
                "distillation.enabled=True",
                "distillation.n_gpus_per_node=1",
                "distillation.nnodes=1",
                "distillation.teacher_models.teacher_model.model_path=dummy-teacher",
                "distillation.teacher_models.teacher_model.inference.tensor_model_parallel_size=1",
                "distillation.teacher_models.teacher_model.inference.name=vllm",
                "distillation.distillation_loss.loss_mode=reverse_kl_topk",
                "distillation.distillation_loss.use_policy_gradient=False",
                "distillation.distillation_loss.use_task_rewards=False",
                "distillation.visual_delta.enabled=True",
                "distillation.visual_delta.reward_scale=0.2",
                "distillation.visual_delta.mask_ratio=0.7",
                "distillation.visual_delta.patch_size=14",
                "distillation.visual_delta.mask_fill_value=0",
                "distillation.visual_delta.seed=0",
            ],
        )

    distillation_config = omega_conf_to_dataclass(config.distillation)
    assert distillation_config.visual_delta.enabled
    assert distillation_config.visual_delta.reward_scale == pytest.approx(0.2)
    assert distillation_config.visual_delta.mask_ratio == pytest.approx(0.7)
    assert distillation_config.distillation_loss.loss_mode == "reverse_kl_topk"
    assert distillation_config.distillation_loss.loss_settings.use_topk
    assert not distillation_config.distillation_loss.use_policy_gradient
    assert is_distillation_only(distillation_config)


def test_visual_delta_distillation_config_accepts_consistent_settings():
    loss_config = DistillationLossConfig(loss_mode="visual_delta", use_policy_gradient=True)
    visual_delta_config = VisualDeltaConfig(enabled=True)
    teacher_config = DistillationTeacherModelConfig(
        model_path="dummy-teacher",
        inference=RolloutConfig(
            name="vllm",
            tensor_model_parallel_size=1,
            prompt_length=16,
            response_length=32,
            max_model_len=64,
        ),
    )

    config = DistillationConfig(
        enabled=True,
        n_gpus_per_node=1,
        nnodes=1,
        teacher_models={"teacher_model": teacher_config},
        distillation_loss=loss_config,
        visual_delta=visual_delta_config,
    )

    assert config.visual_delta.enabled
    assert config.teacher_models["default"].num_replicas == 1
    assert config.teacher_models["default"].inference.prompt_length == 48
    assert config.teacher_models["default"].inference.response_length == 1


@pytest.mark.parametrize("use_policy_gradient", [False, True])
def test_visual_delta_can_augment_reverse_kl_topk(use_policy_gradient):
    loss_config = DistillationLossConfig(loss_mode="reverse_kl_topk", use_policy_gradient=use_policy_gradient, topk=2)
    teacher_config = DistillationTeacherModelConfig(
        model_path="dummy-teacher",
        inference=RolloutConfig(
            name="vllm",
            tensor_model_parallel_size=1,
            prompt_length=16,
            response_length=32,
            max_model_len=64,
        ),
    )

    config = DistillationConfig(
        enabled=True,
        n_gpus_per_node=1,
        nnodes=1,
        teacher_models={"teacher_model": teacher_config},
        distillation_loss=loss_config,
        visual_delta=VisualDeltaConfig(enabled=True, reward_scale=0.01),
    )

    assert config.distillation_loss.loss_mode == "reverse_kl_topk"
    assert config.distillation_loss.loss_settings.use_topk
    assert config.distillation_loss.use_policy_gradient is use_policy_gradient
    assert config.visual_delta.reward_scale == pytest.approx(0.01)
    assert config.teacher_models["default"].inference.engine_kwargs["vllm"]["max_logprobs"] == 2


@pytest.mark.parametrize(
    ("loss_mode", "visual_delta_enabled"),
    [("visual_delta", False), ("k3", True)],
)
def test_visual_delta_distillation_config_rejects_mismatched_enablement(loss_mode, visual_delta_enabled):
    loss_config = DistillationLossConfig(loss_mode=loss_mode, use_policy_gradient=True)
    with pytest.raises(ValueError, match="Visual Delta|visual_delta"):
        DistillationConfig(
            enabled=True,
            distillation_loss=loss_config,
            visual_delta=VisualDeltaConfig(enabled=visual_delta_enabled),
        )


def test_visual_delta_loss_scales_delta_before_policy_gradient_advantage():
    teacher_delta = torch.nested.as_nested_tensor([torch.tensor([[0.5], [-0.25], [0.0]])], layout=torch.jagged)
    data = TensorDict(
        {
            "prompts": torch.tensor([[101]]),
            "responses": torch.tensor([[11, 12]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
            "response_mask": torch.tensor([[1, 1]], dtype=torch.bool),
            "teacher_logprobs": teacher_delta,
        },
        batch_size=[1],
    )

    losses, metrics = compute_visual_delta_loss(
        config=SimpleNamespace(),
        distillation_config=SimpleNamespace(visual_delta=SimpleNamespace(reward_scale=0.2)),
        model_output={},
        data=data,
    )

    torch.testing.assert_close(losses, torch.tensor([[-0.1, 0.05]]))
    assert metrics["distillation/visual_delta_mean"].aggregate() == pytest.approx(0.125)
    assert metrics["distillation/visual_delta_scaled_mean"].aggregate() == pytest.approx(0.025)
    assert metrics["distillation/visual_delta_reward_scale"] == pytest.approx(0.2)
    assert metrics["distillation/visual_delta_positive_fraction"].aggregate() == pytest.approx(0.5)


def test_targeted_prompt_logprobs_normalize_over_full_vocab_then_gather():
    logits = torch.tensor([[2.0, 0.0, -1.0, 1.0], [-0.5, 1.5, 0.5, 0.0]])
    target_ids = torch.tensor([[3, 0], [2, 1]])

    actual = compute_target_logprobs(logits, target_ids)
    expected = torch.gather(torch.log_softmax(logits, dim=-1), dim=-1, index=target_ids)

    torch.testing.assert_close(actual, expected)


def test_vllm_model_runner_patch_returns_only_requested_token_scores():
    vllm_logprobs = pytest.importorskip(
        "vllm.logprobs", reason="vLLM is required to test its targeted prompt-logprob adapter"
    )
    append_logprobs_for_next_position = vllm_logprobs.append_logprobs_for_next_position
    extract_prompt_logprobs = pytest.importorskip(
        "verl.workers.rollout.vllm_rollout.utils",
        reason="vLLM is required to test its targeted prompt-logprob adapter",
    ).extract_prompt_logprobs

    class FakeModel:
        @staticmethod
        def compute_logits(hidden_states):
            return hidden_states

    class FakeRunner:
        def __init__(self):
            target_ids = [[3, 0], [2, 1], [0, 0]]
            self.num_prompt_logprobs = {"request": 2}
            self.requests = {
                "request": SimpleNamespace(
                    prompt_token_ids=[9, 3, 1],
                    num_computed_tokens=0,
                    sampling_params=SimpleNamespace(extra_args={TARGET_PROMPT_LOGPROBS_KEY: target_ids}),
                )
            }
            self.input_batch = SimpleNamespace(
                in_progress_prompt_logprobs_cpu={},
                req_id_to_index={"request": 0},
            )
            self.query_start_loc = SimpleNamespace(np=np.array([0], dtype=np.int32))
            self.model = FakeModel()
            self.synchronized = False

        def _get_prompt_logprobs_dict(self, hidden_states, num_scheduled_tokens):
            raise AssertionError("Native top-k path must not handle a targeted request.")

        def _sync_device(self):
            self.synchronized = True

    runner = FakeRunner()
    assert enable_targeted_prompt_logprobs(runner)
    hidden_states = torch.tensor(
        [
            [2.0, 0.0, -1.0, 1.0],
            [-0.5, 1.5, 0.5, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )

    outputs = runner._get_prompt_logprobs_dict(hidden_states, {"request": 3})
    output = outputs["request"]

    torch.testing.assert_close(
        output.logprob_token_ids,
        torch.tensor([[3, 3, 0], [1, 2, 1]], dtype=torch.int32),
    )
    expected_target_logprobs = compute_target_logprobs(
        hidden_states[:2],
        torch.tensor([[3, 0], [2, 1]]),
    )
    torch.testing.assert_close(output.logprobs[:, 1:], expected_target_logprobs)
    torch.testing.assert_close(output.selected_token_ranks, torch.tensor([3, 3], dtype=torch.int32))
    assert "request" not in runner.num_prompt_logprobs
    assert runner.synchronized

    vllm_prompt_logprobs = vllm_logprobs.create_prompt_logprobs(flat_logprobs=True)
    for token_ids, logprobs, rank in zip(
        output.logprob_token_ids.tolist(),
        output.logprobs.tolist(),
        output.selected_token_ranks.tolist(),
        strict=True,
    ):
        append_logprobs_for_next_position(
            vllm_prompt_logprobs,
            token_ids,
            logprobs,
            [None] * len(token_ids),
            rank,
            num_logprobs=2,
        )
    extracted = {}
    extract_prompt_logprobs(
        SimpleNamespace(prompt_logprobs=vllm_prompt_logprobs),
        num_prompt_logprobs=2,
        result_dict=extracted,
    )
    assert extracted["prompt_ids"] == [[3, 0], [2, 1], [0, 0]]
    torch.testing.assert_close(
        torch.tensor(extracted["prompt_logprobs"][:2]),
        expected_target_logprobs,
    )


def test_visual_delta_corrects_teacher_topk_distribution_and_preserves_mass():
    full_logprobs = torch.nested.as_nested_tensor(
        [torch.log(torch.tensor([[0.6, 0.3], [0.4, 0.4]]))],
        layout=torch.jagged,
    )
    masked_values = torch.log(torch.tensor([[0.2, 0.5], [0.4, 0.4]]))
    visual_delta = torch.nested.nested_tensor_from_jagged(
        full_logprobs.values() - masked_values,
        offsets=full_logprobs.offsets(),
    )

    corrected = _apply_visual_delta_to_teacher_topk(
        teacher_topk_log_probs=full_logprobs,
        visual_delta=visual_delta,
        correction_scale=1.0,
    )

    original_mass = full_logprobs.values().exp().sum(dim=-1)
    corrected_mass = corrected.values().exp().sum(dim=-1)
    torch.testing.assert_close(corrected_mass, original_mass)
    # Token 0 depends positively on vision and gains mass; the second row has
    # zero delta and therefore remains unchanged.
    assert corrected.values()[0, 0] > full_logprobs.values()[0, 0]
    torch.testing.assert_close(corrected.values()[1], full_logprobs.values()[1])


def test_reverse_kl_topk_reports_per_candidate_visual_delta_metrics():
    teacher_scores = torch.nested.as_nested_tensor(
        [
            torch.tensor(
                [
                    [-0.2, -0.4, 0.5, 0.25],
                    [-0.3, -0.6, -0.25, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                ]
            )
        ],
        layout=torch.jagged,
    )
    data = TensorDict(
        {
            "prompts": torch.tensor([[101]]),
            "responses": torch.tensor([[11, 12]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
            "response_mask": torch.tensor([[1, 1]], dtype=torch.bool),
            "teacher_logprobs": teacher_scores,
        },
        batch_size=[1],
    )
    model_output = {
        "distillation_losses": torch.tensor([0.4, 0.2, 0.0]),
        "student_mass": torch.tensor([0.8, 0.7, 0.0]),
        "teacher_mass": torch.tensor([0.9, 0.85, 0.0]),
    }
    distillation_config = SimpleNamespace(
        distillation_loss=SimpleNamespace(loss_mode="reverse_kl_topk", topk=2, use_policy_gradient=True),
        visual_delta=SimpleNamespace(enabled=True, reward_scale=0.2),
    )

    losses, metrics = compute_forward_kl_topk(
        config=SimpleNamespace(),
        distillation_config=distillation_config,
        model_output=model_output,
        data=data,
    )

    torch.testing.assert_close(losses, torch.tensor([[0.4, 0.2]]))
    assert metrics["distillation/visual_delta_mean"].aggregate() == pytest.approx(0.125)
    assert metrics["distillation/visual_delta_scaled_mean"].aggregate() == pytest.approx(0.025)
    assert metrics["distillation/visual_delta_corrected_kl_mean"].aggregate() == pytest.approx(0.3)


def test_reverse_kl_topk_applies_packed_visual_delta_to_same_topk_distribution():
    teacher_ids = torch.nested.as_nested_tensor([torch.tensor([[0, 1], [1, 2], [2, 3]])], layout=torch.jagged)
    teacher_scores = torch.nested.as_nested_tensor(
        [torch.tensor([[-0.2, -1.0, 0.5, 0.1], [-0.3, -1.2, -0.25, 0.0], [-0.5, -1.5, 0.0, 0.0]])],
        layout=torch.jagged,
    )
    distillation_config = SimpleNamespace(
        distillation_loss=SimpleNamespace(
            loss_mode="reverse_kl_topk",
            topk=2,
            log_prob_min_clamp=None,
            use_chunked_topk=False,
        ),
        visual_delta=SimpleNamespace(enabled=True, reward_scale=0.2),
    )

    outputs = compute_topk_loss(
        config=SimpleNamespace(strategy="fsdp"),
        distillation_config=distillation_config,
        data={"teacher_ids": teacher_ids, "teacher_logprobs": teacher_scores},
        student_logits=torch.randn(1, 3, 5),
        data_format="thd",
    )

    assert all(output.shape == (1, 3) for output in outputs.values())


def test_topk_visual_delta_changes_supervised_kl_gradient():
    teacher_ids = torch.nested.as_nested_tensor(
        [torch.tensor([[0, 1], [1, 2]])],
        layout=torch.jagged,
    )
    teacher_scores = torch.nested.as_nested_tensor(
        [
            torch.tensor(
                [
                    [torch.log(torch.tensor(0.6)), torch.log(torch.tensor(0.3)), 1.0, -0.5],
                    [torch.log(torch.tensor(0.5)), torch.log(torch.tensor(0.25)), -0.25, 0.75],
                ]
            )
        ],
        layout=torch.jagged,
    )
    loss_config = SimpleNamespace(
        loss_mode="reverse_kl_topk",
        topk=2,
        log_prob_min_clamp=None,
        use_chunked_topk=False,
    )

    def compute_grad(correction_scale):
        logits = torch.tensor(
            [[[0.2, -0.1, 0.4], [-0.3, 0.5, 0.1]]],
            requires_grad=True,
        )
        outputs = compute_topk_loss(
            config=SimpleNamespace(strategy="fsdp"),
            distillation_config=SimpleNamespace(
                distillation_loss=loss_config,
                visual_delta=SimpleNamespace(enabled=True, reward_scale=correction_scale),
            ),
            data={"teacher_ids": teacher_ids, "teacher_logprobs": teacher_scores},
            student_logits=logits,
            data_format="thd",
        )
        outputs["distillation_losses"].sum().backward()
        return logits.grad

    uncorrected_grad = compute_grad(0.0)
    corrected_grad = compute_grad(1.0)
    assert not torch.allclose(corrected_grad, uncorrected_grad)


def test_teacher_manager_returns_full_minus_masked_logprobs():
    class FakeTeacherClient:
        def __init__(self):
            self.calls = []

        async def generate(self, **kwargs):
            self.calls.append(kwargs)
            is_masked = np.asarray(kwargs["image_data"][0]).min() == 0
            logprobs = [[-1.5], [-1.75], [0.0]] if is_masked else [[-1.0], [-2.0], [0.0]]
            return SimpleNamespace(
                extra_fields={
                    "prompt_ids": [[11], [12], [0]],
                    "prompt_logprobs": logprobs,
                }
            )

    client = FakeTeacherClient()
    manager = AsyncTeacherLLMServerManager.__new__(AsyncTeacherLLMServerManager)
    manager.distillation_loss_config = DistillationLossConfig(loss_mode="visual_delta", use_policy_gradient=True)
    manager.visual_delta_config = VisualDeltaConfig(
        enabled=True, mask_ratio=0.5, patch_size=14, mask_fill_value=0, seed=7
    )
    manager.teacher_key = "data_source"
    manager.teacher_model_configs = {"default": SimpleNamespace(inference=SimpleNamespace(temperature=1.0))}
    manager.teacher_client = {"default": client}
    image = Image.new("RGB", (28, 28), color=(255, 255, 255))

    teacher_ids, visual_delta = asyncio.run(
        manager.compute_teacher_logprobs_single(sequence_ids=[101, 11, 12], multi_modal_data={"images": [image]})
    )

    torch.testing.assert_close(teacher_ids, torch.tensor([[11], [12], [0]], dtype=torch.int32))
    torch.testing.assert_close(visual_delta, torch.tensor([[0.5], [-0.25], [0.0]]))
    assert len(client.calls) == 2
    assert all(call["sampling_params"]["prompt_logprobs"] == 0 for call in client.calls)
    assert np.asarray(image).min() == 255
    assert sorted(np.asarray(call["image_data"][0]).min() for call in client.calls) == [0, 255]


def test_teacher_manager_requests_masked_scores_for_full_image_topk_ids():
    class FakeTeacherClient:
        def __init__(self):
            self.calls = []

        async def generate(self, **kwargs):
            self.calls.append(kwargs)
            num_logprobs = kwargs["sampling_params"]["prompt_logprobs"]
            is_masked = np.asarray(kwargs["image_data"][0]).min() == 0
            if num_logprobs == 2:
                if is_masked:
                    ids = kwargs["sampling_params"]["extra_args"][TARGET_PROMPT_LOGPROBS_KEY]
                    logprobs = [[-0.8, -0.5], [-1.0, -1.0], [0.0, 0.0]]
                else:
                    ids = [[21, 22], [31, 32], [0, 0]]
                    logprobs = [[-0.2, -0.4], [-0.3, -0.6], [0.0, 0.0]]
            else:
                raise AssertionError(f"Unexpected prompt_logprobs={num_logprobs}")
            return SimpleNamespace(extra_fields={"prompt_ids": ids, "prompt_logprobs": logprobs})

    client = FakeTeacherClient()
    manager = AsyncTeacherLLMServerManager.__new__(AsyncTeacherLLMServerManager)
    manager.distillation_loss_config = DistillationLossConfig(
        loss_mode="reverse_kl_topk", use_policy_gradient=True, topk=2
    )
    manager.visual_delta_config = VisualDeltaConfig(
        enabled=True, mask_ratio=0.5, patch_size=14, mask_fill_value=0, seed=7
    )
    manager.teacher_key = "data_source"
    manager.teacher_model_configs = {"default": SimpleNamespace(inference=SimpleNamespace(temperature=1.0))}
    manager.teacher_client = {"default": client}
    image = Image.new("RGB", (28, 28), color=(255, 255, 255))

    teacher_ids, teacher_scores = asyncio.run(
        manager.compute_teacher_logprobs_single(sequence_ids=[101, 11, 12], multi_modal_data={"images": [image]})
    )

    torch.testing.assert_close(
        teacher_ids,
        torch.tensor([[21, 22], [31, 32], [0, 0]], dtype=torch.int32),
    )
    torch.testing.assert_close(
        teacher_scores,
        torch.tensor([[-0.2, -0.4, 0.6, 0.1], [-0.3, -0.6, 0.7, 0.4], [0.0, 0.0, 0.0, 0.0]]),
    )
    assert len(client.calls) == 2
    assert all(call["sampling_params"]["prompt_logprobs"] == 2 for call in client.calls)
    assert all(call["sampling_params"]["flat_logprobs"] for call in client.calls)
    assert TARGET_PROMPT_LOGPROBS_KEY not in (client.calls[0]["sampling_params"].get("extra_args") or {})
    assert client.calls[1]["sampling_params"]["extra_args"][TARGET_PROMPT_LOGPROBS_KEY] == [
        [21, 22],
        [31, 32],
        [0, 0],
    ]


def test_teacher_manager_keeps_single_pass_when_visual_delta_is_disabled():
    class FakeTeacherClient:
        def __init__(self):
            self.calls = []

        async def generate(self, **kwargs):
            self.calls.append(kwargs)
            return SimpleNamespace(
                extra_fields={
                    "prompt_ids": [[11], [12], [0]],
                    "prompt_logprobs": [[-1.0], [-2.0], [0.0]],
                }
            )

    client = FakeTeacherClient()
    manager = AsyncTeacherLLMServerManager.__new__(AsyncTeacherLLMServerManager)
    manager.distillation_loss_config = DistillationLossConfig(loss_mode="reverse_kl", use_policy_gradient=True)
    manager.visual_delta_config = VisualDeltaConfig(enabled=False)
    manager.teacher_key = "data_source"
    manager.teacher_model_configs = {"default": SimpleNamespace(inference=SimpleNamespace(temperature=1.0))}
    manager.teacher_client = {"default": client}

    teacher_ids, teacher_logprobs = asyncio.run(manager.compute_teacher_logprobs_single(sequence_ids=[101, 11, 12]))

    torch.testing.assert_close(teacher_ids, torch.tensor([[11], [12], [0]], dtype=torch.int32))
    torch.testing.assert_close(teacher_logprobs, torch.tensor([[-1.0], [-2.0], [0.0]]))
    assert len(client.calls) == 1
