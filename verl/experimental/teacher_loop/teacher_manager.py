# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
import hashlib
import logging
import os
from typing import Any, Optional
from uuid import uuid4

import numpy as np
import torch
from omegaconf import DictConfig
from PIL import Image
from torch.nn import functional as F

from verl.utils.config import omega_conf_to_dataclass
from verl.workers.config import (
    DistillationConfig,
    DistillationLossConfig,
    DistillationTeacherModelConfig,
    VisualDeltaConfig,
)
from verl.workers.rollout.llm_server import LLMServerClient
from verl.workers.rollout.vllm_rollout.targeted_prompt_logprobs import TARGET_PROMPT_LOGPROBS_KEY

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


def _derive_image_mask_seed(image: Image.Image, base_seed: int, image_index: int) -> int:
    """Derive a stable seed so repeated rollouts of one image share a mask."""
    digest = hashlib.sha256()
    digest.update(str(base_seed).encode())
    digest.update(str(image_index).encode())
    digest.update(image.mode.encode())
    digest.update(str(image.size).encode())
    digest.update(image.tobytes())
    return int.from_bytes(digest.digest()[:8], byteorder="little", signed=False)


def _mask_image_patches(image: Image.Image, config: VisualDeltaConfig, image_index: int = 0) -> Image.Image:
    """Return a patch-masked RGB copy without mutating the rollout image."""
    if not isinstance(image, Image.Image):
        raise TypeError(f"Visual Delta currently requires PIL images, got {type(image)!r}.")

    rgb_image = image.convert("RGB")
    pixels = np.asarray(rgb_image).copy()
    height, width = pixels.shape[:2]
    patch_size = config.patch_size
    grid_height = (height + patch_size - 1) // patch_size
    grid_width = (width + patch_size - 1) // patch_size
    num_patches = grid_height * grid_width
    num_masked = int(num_patches * config.mask_ratio + 0.5)
    if num_masked == 0:
        return rgb_image.copy()

    seed = _derive_image_mask_seed(rgb_image, config.seed, image_index)
    masked_indices = np.random.default_rng(seed).choice(num_patches, size=num_masked, replace=False)
    for patch_index in masked_indices:
        row, col = divmod(int(patch_index), grid_width)
        row_start, col_start = row * patch_size, col * patch_size
        pixels[
            row_start : min(row_start + patch_size, height),
            col_start : min(col_start + patch_size, width),
        ] = config.mask_fill_value
    return Image.fromarray(pixels)


def _mask_visual_patches(images: list[Any], config: VisualDeltaConfig) -> list[Image.Image]:
    """Create deterministic counterfactual copies for all images in a request."""
    return [_mask_image_patches(image, config, image_index=i) for i, image in enumerate(images)]


def _get_teacher_sampling_params(
    teacher_model_config: DistillationTeacherModelConfig,
    distillation_loss_config: DistillationLossConfig,
) -> dict[str, Any]:
    """Get sampling parameters for teacher model when computing log probabilities for distillation."""
    # Temperature has no effect on prompt_logprobs: the teacher performs a forward pass over
    # existing tokens (no sampling). Always use temperature=1.0 regardless of the config value.
    # The default distillation.yaml copies the student rollout temperature via Hydra interpolation
    # (temperature: ${oc.select:actor_rollout_ref.rollout.temperature}), which causes a spurious
    # crash when rollout.temperature != 1.0.
    if teacher_model_config.inference.temperature != 1.0:
        logger.warning(
            "Teacher inference temperature is set to %.1f, but temperature has no effect "
            "on prompt_logprobs (forward pass only). Using temperature=1.0.",
            teacher_model_config.inference.temperature,
        )
    num_logprobs = distillation_loss_config.topk if distillation_loss_config.loss_settings.use_topk else 0
    return {
        "max_tokens": 1,
        "temperature": 1.0,
        "prompt_logprobs": num_logprobs,
    }


def _pad_teacher_outputs(
    teacher_ids: torch.Tensor,
    teacher_logprobs: torch.Tensor,
    prompt_width: int,
    response_width: int,
    prompt_length: int,
    response_length: int,
    pad_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    # TODO(wuxibin): remove padding and use tensordict.
    left_pad_size = prompt_width - prompt_length
    right_pad_size = response_width - response_length
    padding = (0, 0, left_pad_size, right_pad_size)
    return (
        F.pad(teacher_ids, padding, value=pad_token_id).unsqueeze(0),
        F.pad(teacher_logprobs, padding, value=0.0).unsqueeze(0),
    )


class AsyncTeacherLLMServerManager:
    """Teacher-specific async client used for distillation logprob computation."""

    def __init__(
        self,
        config: DictConfig,
        teacher_client: dict[str, LLMServerClient],
    ):
        self.distillation_config: DistillationConfig = omega_conf_to_dataclass(config.distillation)
        self.distillation_loss_config: DistillationLossConfig = self.distillation_config.distillation_loss
        self.visual_delta_config: VisualDeltaConfig = self.distillation_config.visual_delta
        self.teacher_key: str = self.distillation_config.teacher_key

        self.teacher_model_configs: dict[str, DistillationTeacherModelConfig] = self.distillation_config.teacher_models
        expected = set(self.teacher_model_configs)
        if set(teacher_client.keys()) != expected:
            raise ValueError(
                f"teacher client keys {sorted(teacher_client.keys())} "
                f"do not match teacher routing keys {sorted(expected)}."
            )
        self.teacher_client: dict[str, LLMServerClient] = teacher_client

    def _resolve_teacher_key(self, routing_key: Optional[str]) -> str:
        if len(self.teacher_model_configs) == 1:
            # Single-teacher path: route everything to the one teacher regardless of the sample's key.
            return next(iter(self.teacher_model_configs))
        if routing_key is None:
            raise ValueError(
                f"Routing key is required for multi-teacher distillation "
                f"(configured via distillation.teacher_key={self.teacher_key!r})."
            )
        if routing_key not in self.teacher_model_configs:
            raise ValueError(
                f"No teacher configured for routing key {routing_key!r}. "
                f"Configured teachers: {sorted(self.teacher_model_configs)}."
            )
        return routing_key

    async def compute_teacher_logprobs_single(
        self,
        sequence_ids: list[int],
        multi_modal_data: Optional[dict[str, Any]] = None,
        mm_processor_kwargs: Optional[dict[str, Any]] = None,
        routing_key: Optional[str] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute teacher scores for a single unpadded student sequence.

        For standalone Visual Delta and sampled reverse KL, the second return
        value is the sampled-token ``full_logprob - masked_logprob`` delta.
        When Visual Delta augments reverse-KL-top-k, one aligned delta per
        full-image teacher top-k token is packed after the ordinary top-k
        scores. The full-image IDs are passed into the masked vLLM worker so it
        gathers those exact scores on-device. Reusing the teacher tensors keeps
        the actor/trainer data flow unchanged.
        """
        multi_modal_data = multi_modal_data or {}
        teacher_key = self._resolve_teacher_key(routing_key)
        teacher_model_config = self.teacher_model_configs[teacher_key]
        client = self.teacher_client[teacher_key]
        sampling_params = _get_teacher_sampling_params(teacher_model_config, self.distillation_loss_config)

        async def score(
            modal_data: dict[str, Any], request_sampling_params: Optional[dict[str, Any]] = None
        ) -> tuple[torch.Tensor, torch.Tensor]:
            teacher_output = await client.generate(
                request_id=uuid4().hex,
                prompt_ids=sequence_ids,
                sampling_params=request_sampling_params or sampling_params,
                image_data=modal_data.get("images"),
                video_data=modal_data.get("videos"),
                audio_data=modal_data.get("audios"),
                mm_processor_kwargs=mm_processor_kwargs,
            )
            # Shapes: S, (1 or K), where S is sequence length and K is the
            # configured top-k. Estimator modes return only the sampled token.
            teacher_ids = torch.tensor(teacher_output.extra_fields["prompt_ids"], dtype=torch.int32)
            teacher_logprobs = torch.tensor(teacher_output.extra_fields["prompt_logprobs"])
            assert teacher_ids.shape[0] == teacher_logprobs.shape[0] == len(sequence_ids)
            return teacher_ids, teacher_logprobs

        if not self.visual_delta_config.enabled:
            return await score(multi_modal_data)

        images = multi_modal_data.get("images")
        if images is None or len(images) == 0:
            raise ValueError("Visual Delta is enabled, but the teacher request contains no images.")
        masked_modal_data = dict(multi_modal_data)
        masked_modal_data["images"] = _mask_visual_patches(images, self.visual_delta_config)

        loss_mode = self.distillation_loss_config.loss_mode
        if loss_mode == "reverse_kl_topk":
            # vLLM 0.19 stores primitive arrays instead of one Python Logprob
            # object per position/candidate, substantially reducing host memory.
            full_sampling_params = dict(sampling_params)
            full_sampling_params["flat_logprobs"] = True
            full_ids, full_logprobs = await score(
                multi_modal_data,
                request_sampling_params=full_sampling_params,
            )
            masked_sampling_params = dict(full_sampling_params)
            masked_sampling_params["extra_args"] = {
                **(masked_sampling_params.get("extra_args") or {}),
                TARGET_PROMPT_LOGPROBS_KEY: full_ids.tolist(),
            }
            masked_ids, masked_logprobs = await score(
                masked_modal_data,
                request_sampling_params=masked_sampling_params,
            )
            if not torch.equal(masked_ids, full_ids):
                raise RuntimeError(
                    "Masked vLLM targeted prompt logprobs did not return the full-image teacher's "
                    "top-k token IDs in the same order."
                )
            if masked_logprobs.shape != full_logprobs.shape:
                raise RuntimeError(
                    "Masked vLLM targeted prompt logprobs returned the wrong shape: "
                    f"{masked_logprobs.shape} != {full_logprobs.shape}."
                )
            visual_delta = full_logprobs - masked_logprobs
            return full_ids, torch.cat((full_logprobs, visual_delta), dim=-1)

        (full_ids, full_logprobs), (masked_ids, masked_logprobs) = await asyncio.gather(
            score(multi_modal_data), score(masked_modal_data)
        )
        if not torch.equal(full_ids, masked_ids):
            raise RuntimeError("Full and masked teacher passes returned different token ids.")
        if full_logprobs.shape != masked_logprobs.shape:
            raise RuntimeError(
                "Full and masked teacher passes returned different log-probability shapes: "
                f"{full_logprobs.shape} != {masked_logprobs.shape}."
            )
        visual_delta = full_logprobs - masked_logprobs
        if loss_mode == "reverse_kl":
            # Column 0 is the ordinary full-image teacher log-probability;
            # column 1 is the independently-scaled Visual Delta reward.
            return torch.cat((full_ids, full_ids), dim=-1), torch.cat((full_logprobs, visual_delta), dim=-1)
        return full_ids, visual_delta
