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

import pytest

from verl.utils.reward_score import default_compute_score


@pytest.mark.parametrize("ground_truth", ["A", "100", "1:1", "Yes"])
def test_virl39k_reward_route(ground_truth):
    solution = rf"<think>reasoning</think>\n\boxed{{{ground_truth}}}"

    score = default_compute_score("PAPOGalaxy/PAPO_ViRL39K_train", solution, ground_truth)

    assert score == pytest.approx(1.0)
