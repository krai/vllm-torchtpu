# Copyright 2026 Google LLC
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
from types import SimpleNamespace

from vllm_torchtpu.dp_session_affinity import _dp_size, rank_for, session_key


def test_key_is_the_first_user_message_and_stays_across_turns():
    turn1 = [{"role": "system", "content": "tools"}, {"role": "user", "content": "hi A"}]
    turn2 = turn1 + [
        {"role": "assistant", "content": "ok"},
        {"role": "tool", "content": "r"},
        {"role": "user", "content": "more"},
    ]
    assert session_key(turn1) == session_key(turn2) == "hi A"
    assert session_key([{"role": "system", "content": "x"}]) is None


def test_list_content_and_objects():
    parts = [{"type": "text", "text": "hi"}]
    assert session_key([SimpleNamespace(role="user", content=parts)]) == session_key(
        [{"role": "user", "content": parts}]
    )


def test_rank_is_deterministic_and_spreads():
    ranks = [rank_for(f"conversation {i}", 4) for i in range(400)]
    assert ranks == [rank_for(f"conversation {i}", 4) for i in range(400)]
    assert all(60 < ranks.count(r) < 140 for r in range(4))


def test_dp_size_from_the_engine_client():
    pc = SimpleNamespace(data_parallel_size=4)
    serving = SimpleNamespace(engine_client=SimpleNamespace(vllm_config=SimpleNamespace(parallel_config=pc)))
    assert _dp_size(serving) == 4
    assert _dp_size(SimpleNamespace()) == 1
