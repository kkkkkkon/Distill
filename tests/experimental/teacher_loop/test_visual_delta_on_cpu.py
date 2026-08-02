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
from verl.trainer.distillation.losses import compute_forward_kl_topk, compute_topk_loss, compute_visual_delta_loss
from verl.utils.config import omega_conf_to_dataclass
from verl.workers.config import (
    DistillationConfig,
    DistillationLossConfig,
    DistillationTeacherModelConfig,
    RolloutConfig,
    VisualDeltaConfig,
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


def test_visual_delta_hydra_overrides_match_perp_script():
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
                "distillation.distillation_loss.use_policy_gradient=True",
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


def test_visual_delta_can_augment_reverse_kl_topk():
    loss_config = DistillationLossConfig(loss_mode="reverse_kl_topk", use_policy_gradient=True, topk=2)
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
    assert config.visual_delta.reward_scale == pytest.approx(0.01)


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


def test_reverse_kl_topk_adds_scaled_visual_delta_to_advantage_only():
    teacher_scores = torch.nested.as_nested_tensor(
        [
            torch.tensor(
                [
                    [-0.2, -0.4, 0.5],
                    [-0.3, -0.6, -0.25],
                    [0.0, 0.0, 0.0],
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
        distillation_loss=SimpleNamespace(loss_mode="reverse_kl_topk", topk=2),
        visual_delta=SimpleNamespace(enabled=True, reward_scale=0.2),
    )

    losses, metrics = compute_forward_kl_topk(
        config=SimpleNamespace(),
        distillation_config=distillation_config,
        model_output=model_output,
        data=data,
    )

    # Combined advantage = -reverse_kl_loss + scale * visual_delta.
    # The function returns its negative because the shared PG path negates it.
    torch.testing.assert_close(losses, torch.tensor([[0.3, 0.25]]))
    assert metrics["distillation/reverse_kl_topk_loss_mean"].aggregate() == pytest.approx(0.3)
    assert metrics["distillation/visual_delta_scaled_mean"].aggregate() == pytest.approx(0.025)
    assert metrics["distillation/combined_advantage_mean"].aggregate() == pytest.approx(-0.275)


def test_reverse_kl_topk_excludes_packed_visual_delta_from_kl_distribution():
    teacher_ids = torch.nested.as_nested_tensor([torch.tensor([[0, 1, 3], [1, 2, 4], [2, 3, 0]])], layout=torch.jagged)
    teacher_scores = torch.nested.as_nested_tensor(
        [torch.tensor([[-0.2, -1.0, 0.5], [-0.3, -1.2, -0.25], [-0.5, -1.5, 0.0]])], layout=torch.jagged
    )
    distillation_config = SimpleNamespace(
        distillation_loss=SimpleNamespace(
            loss_mode="reverse_kl_topk",
            topk=2,
            log_prob_min_clamp=None,
            use_chunked_topk=False,
        ),
        visual_delta=SimpleNamespace(enabled=True),
    )

    outputs = compute_topk_loss(
        config=SimpleNamespace(strategy="fsdp"),
        distillation_config=distillation_config,
        data={"teacher_ids": teacher_ids, "teacher_logprobs": teacher_scores},
        student_logits=torch.randn(1, 3, 5),
        data_format="thd",
    )

    assert all(output.shape == (1, 3) for output in outputs.values())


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


def test_teacher_manager_packs_topk_and_visual_delta_for_combined_reward():
    class FakeTeacherClient:
        def __init__(self):
            self.calls = []

        async def generate(self, **kwargs):
            self.calls.append(kwargs)
            num_logprobs = kwargs["sampling_params"]["prompt_logprobs"]
            is_masked = np.asarray(kwargs["image_data"][0]).min() == 0
            if num_logprobs == 2:
                assert not is_masked
                ids = [[21, 22], [31, 32], [0, 0]]
                logprobs = [[-0.2, -0.4], [-0.3, -0.6], [0.0, 0.0]]
            else:
                ids = [[11], [12], [0]]
                logprobs = [[-1.5], [-1.75], [0.0]] if is_masked else [[-1.0], [-2.0], [0.0]]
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
        torch.tensor([[21, 22, 11], [31, 32, 12], [0, 0, 0]], dtype=torch.int32),
    )
    torch.testing.assert_close(
        teacher_scores,
        torch.tensor([[-0.2, -0.4, 0.5], [-0.3, -0.6, -0.25], [0.0, 0.0, 0.0]]),
    )
    assert sorted(call["sampling_params"]["prompt_logprobs"] for call in client.calls) == [0, 0, 2]
    assert len(client.calls) == 3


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
