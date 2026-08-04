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

"""Exact per-position prompt logprobs for a caller-provided token set.

vLLM's public prompt-logprob API selects its own top-k tokens. Visual Delta
instead needs the masked teacher score for the full-image teacher's top-k IDs,
which differ at every sequence position. This module patches the vLLM v1 model
runner instance to gather those IDs on-device and return only ``[S, K]``.
"""

from types import MethodType
from typing import Any

import torch

TARGET_PROMPT_LOGPROBS_KEY = "verl_target_prompt_logprob_token_ids"
_TARGET_LOGPROBS_CHUNK_SIZE = 1024
_PATCH_MARKER = "_verl_targeted_prompt_logprobs_enabled"


def compute_target_logprobs(logits: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
    """Compute normalized logprobs only for ``target_ids``.

    The normalization still covers the complete vocabulary; only the result
    transferred out of the worker is restricted to K targets.
    """
    if logits.ndim != 2 or target_ids.ndim != 2:
        raise ValueError(f"Expected rank-2 logits and target IDs, got {logits.shape=} and {target_ids.shape=}.")
    if logits.shape[0] != target_ids.shape[0]:
        raise ValueError(
            f"Logits and target IDs must have the same number of positions, got {logits.shape=} "
            f"and {target_ids.shape=}."
        )
    if target_ids.numel() and (target_ids.min() < 0 or target_ids.max() >= logits.shape[-1]):
        raise ValueError(f"Target token IDs must be in [0, {logits.shape[-1]}).")

    logits_fp32 = logits.float()
    target_logits = torch.gather(logits_fp32, dim=-1, index=target_ids.long())
    return target_logits - torch.logsumexp(logits_fp32, dim=-1, keepdim=True)


def _get_target_ids(request: Any) -> Any:
    sampling_params = getattr(request, "sampling_params", None)
    extra_args = getattr(sampling_params, "extra_args", None) or {}
    return extra_args.get(TARGET_PROMPT_LOGPROBS_KEY)


def _validate_target_ids(target_ids: Any, prompt_length: int, topk: int, request_id: str) -> None:
    if not isinstance(target_ids, list) or len(target_ids) != prompt_length:
        raise ValueError(
            f"Targeted prompt logprobs for request {request_id!r} require one token-ID row per prompt "
            f"position ({prompt_length}), but got {type(target_ids).__name__} with "
            f"length {len(target_ids) if isinstance(target_ids, list) else 'unknown'}."
        )
    if any(not isinstance(row, list) or len(row) != topk for row in target_ids):
        raise ValueError(
            f"Targeted prompt logprobs for request {request_id!r} require exactly {topk} token IDs "
            "at every prompt position."
        )


def _compute_target_logprobs_chunked(
    model: Any,
    hidden_states: torch.Tensor,
    target_ids: torch.Tensor,
) -> torch.Tensor:
    chunks = []
    for start in range(0, hidden_states.shape[0], _TARGET_LOGPROBS_CHUNK_SIZE):
        end = min(start + _TARGET_LOGPROBS_CHUNK_SIZE, hidden_states.shape[0])
        logits = model.compute_logits(hidden_states[start:end])
        chunks.append(compute_target_logprobs(logits, target_ids[start:end]))
    return torch.cat(chunks, dim=0) if len(chunks) > 1 else chunks[0]


def _targeted_get_prompt_logprobs_dict(
    self: Any,
    hidden_states: torch.Tensor,
    num_scheduled_tokens: dict[str, int],
) -> dict[str, Any]:
    """vLLM 0.19 model-runner hook with a fallback to its native top-k path."""
    from vllm.v1.outputs import LogprobsTensors

    original_method = self._verl_original_get_prompt_logprobs_dict
    original_num_prompt_logprobs = self.num_prompt_logprobs
    targeted_requests = {
        request_id: _get_target_ids(self.requests[request_id])
        for request_id in original_num_prompt_logprobs
        if _get_target_ids(self.requests[request_id]) is not None
    }
    if not targeted_requests:
        return original_method(hidden_states, num_scheduled_tokens)

    # Let vLLM process ordinary prompt-logprob requests unchanged. It mutates
    # this dictionary when a request finishes, so retain only unfinished ones.
    regular_requests = {
        request_id: num_logprobs
        for request_id, num_logprobs in original_num_prompt_logprobs.items()
        if request_id not in targeted_requests
    }
    self.num_prompt_logprobs = regular_requests
    try:
        prompt_logprobs_dict = original_method(hidden_states, num_scheduled_tokens) if regular_requests else {}
        unfinished_regular_requests = self.num_prompt_logprobs
    except Exception:
        self.num_prompt_logprobs = original_num_prompt_logprobs
        raise

    targeted_num_logprobs = {request_id: original_num_prompt_logprobs[request_id] for request_id in targeted_requests}
    self.num_prompt_logprobs = {**unfinished_regular_requests, **targeted_num_logprobs}

    in_progress_dict = self.input_batch.in_progress_prompt_logprobs_cpu
    completed_prefill_requests = []
    for request_id, target_ids in targeted_requests.items():
        num_tokens = num_scheduled_tokens.get(request_id)
        if num_tokens is None:
            continue

        request = self.requests[request_id]
        if request.prompt_token_ids is None:
            raise ValueError("Targeted prompt logprobs require prompt token IDs, not prompt embeddings.")

        prompt_token_ids = request.prompt_token_ids
        prompt_length = len(prompt_token_ids)
        topk = targeted_num_logprobs[request_id]
        _validate_target_ids(target_ids, prompt_length, topk, request_id)

        logprobs_tensors = in_progress_dict.get(request_id)
        if not logprobs_tensors:
            # vLLM represents prompt logprobs as the actual prompt token plus
            # K returned tokens. The actual token receives rank K+1 below, so
            # verl's extractor drops it and retains exactly the requested IDs.
            logprobs_tensors = LogprobsTensors.empty_cpu(prompt_length - 1, topk + 1)
            in_progress_dict[request_id] = logprobs_tensors

        start_index = request.num_computed_tokens
        start_token = start_index + 1
        num_remaining_tokens = prompt_length - start_token
        if num_tokens <= num_remaining_tokens:
            num_logits = num_tokens
        else:
            num_logits = num_remaining_tokens
            completed_prefill_requests.append(request_id)
            prompt_logprobs_dict[request_id] = logprobs_tensors

        if num_logits <= 0:
            continue

        request_index = self.input_batch.req_id_to_index[request_id]
        hidden_offset = self.query_start_loc.np[request_index].item()
        prompt_hidden_states = hidden_states[hidden_offset : hidden_offset + num_logits]
        target_ids_tensor = torch.as_tensor(
            target_ids[start_index : start_index + num_logits],
            dtype=torch.long,
            device=hidden_states.device,
        )
        target_logprobs = _compute_target_logprobs_chunked(
            self.model,
            prompt_hidden_states,
            target_ids_tensor,
        )

        actual_token_ids = torch.as_tensor(
            prompt_token_ids[start_token : start_token + num_logits],
            dtype=torch.int32,
            device=hidden_states.device,
        ).unsqueeze(-1)
        output_token_ids = torch.cat((actual_token_ids, target_ids_tensor.to(torch.int32)), dim=-1)
        output_logprobs = torch.cat(
            (
                torch.zeros((num_logits, 1), dtype=torch.float32, device=hidden_states.device),
                target_logprobs,
            ),
            dim=-1,
        )
        actual_token_ranks = torch.full(
            (num_logits,),
            topk + 1,
            dtype=torch.int32,
            device=hidden_states.device,
        )

        chunk_slice = slice(start_index, start_index + num_logits)
        logprobs_tensors.logprob_token_ids[chunk_slice].copy_(output_token_ids, non_blocking=True)
        logprobs_tensors.logprobs[chunk_slice].copy_(output_logprobs, non_blocking=True)
        logprobs_tensors.selected_token_ranks[chunk_slice].copy_(actual_token_ranks, non_blocking=True)

    for request_id in completed_prefill_requests:
        del self.num_prompt_logprobs[request_id]
        del in_progress_dict[request_id]

    if completed_prefill_requests:
        self._sync_device()
    return prompt_logprobs_dict


def enable_targeted_prompt_logprobs(model_runner: Any) -> bool:
    """Install targeted prompt-logprob support on a vLLM model runner."""
    if getattr(model_runner, _PATCH_MARKER, False):
        return True
    original_method = getattr(model_runner, "_get_prompt_logprobs_dict", None)
    if original_method is None:
        return False
    model_runner._verl_original_get_prompt_logprobs_dict = original_method
    model_runner._get_prompt_logprobs_dict = MethodType(_targeted_get_prompt_logprobs_dict, model_runner)
    setattr(model_runner, _PATCH_MARKER, True)
    return True
