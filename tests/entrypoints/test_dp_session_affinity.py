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
import asyncio
import logging
from types import SimpleNamespace

import pytest

from vllm_torchtpu import dp_session_affinity, envs
from vllm_torchtpu.dp_session_affinity import (
    _KNOB,
    _Decisions,
    _dp_size,
    _patch_chat_serving,
    affinity_key,
    enabled,
    key_sources,
    rank_for,
    session_key,
)
from vllm_torchtpu.env_validation import find_unread_env_vars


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


def test_the_knob_is_a_registered_setting(monkeypatch):
    # The start check of the platform reports a set VLLM_* name that no
    # registry reads.
    assert find_unread_env_vars([_KNOB], envs.environment_variables, ()) == []
    monkeypatch.setenv(_KNOB, " session ")
    assert envs.VLLM_TPU_DP_SESSION_AFFINITY == "session"
    assert enabled()
    monkeypatch.setenv(_KNOB, "0")
    assert not enabled()


def test_the_knob_stays_out_of_the_compile_cache_key():
    # A serving-only setting: each value must reuse the same compiled model.
    tpu_compiler = pytest.importorskip("vllm_torchtpu.compilation.tpu_compiler")
    assert _KNOB in tpu_compiler._TPU_COMPILE_ENV_IGNORED


def test_the_knob_selects_the_key_sources(monkeypatch):
    assert key_sources("1") == (("message", ()),)
    assert key_sources("0") == key_sources("") == ()
    assert key_sources(" Parent, session ,message") == (
        ("parent", ("X-Dynamo-Parent-Session-ID",)),
        ("session", ("X-Session-ID", "X-Correlation-ID")),
        ("message", ()),
    )
    assert key_sources("header:X-Conversation-ID") == (
        ("header:X-Conversation-ID", ("X-Conversation-ID",)),
    )
    monkeypatch.setenv("VLLM_TPU_DP_SESSION_AFFINITY", "session")
    assert [label for label, _ in key_sources()] == ["session"]
    for bad in ("sesion", "session,", "header:", "2"):
        with pytest.raises(ValueError, match="unknown key source"):
            key_sources(bad)


def test_the_first_source_that_the_request_has_gives_the_key():
    sources = key_sources("parent,session,message")
    messages = [{"role": "user", "content": "hi A"}]
    child = {"X-Dynamo-Parent-Session-ID": "p1", "X-Correlation-ID": "c1"}
    assert affinity_key(sources, child, messages) == ("parent", "p1")
    turn = {"X-Correlation-ID": "c1"}
    assert affinity_key(sources, turn, messages) == ("session", "c1")
    both = {"X-Session-ID": "s1", "X-Correlation-ID": "c1"}
    assert affinity_key(sources, both, messages) == ("session", "s1")
    # An empty header value is no key.
    empty = {"X-Correlation-ID": ""}
    assert affinity_key(sources, empty, messages) == ("message", "hi A")
    assert affinity_key(sources, None, messages) == ("message", "hi A")
    assert affinity_key(key_sources("parent,session"), {}, messages) is None
    no_parent = key_sources("session,message")
    assert affinity_key(no_parent, child, messages) == ("session", "c1")
    assert affinity_key(key_sources("1"), child, messages) == ("message", "hi A")


def test_header_names_ignore_case_in_a_real_request():
    headers = pytest.importorskip("starlette.datastructures").Headers(
        {"x-correlation-id": "c1"}
    )
    assert affinity_key(key_sources("session"), headers, None) == ("session", "c1")


def test_a_subagent_goes_to_the_engine_of_its_parent():
    sources = key_sources("parent,session")
    for i in range(50):
        parent = affinity_key(sources, {"X-Correlation-ID": f"conv-{i}"}, None)
        child = affinity_key(
            sources,
            {"X-Dynamo-Parent-Session-ID": f"conv-{i}", "X-Correlation-ID": f"s-{i}"},
            None,
        )
        assert parent == ("session", f"conv-{i}")
        assert child == ("parent", f"conv-{i}")
        assert rank_for(parent[1], 4) == rank_for(child[1], 4)


def test_decisions_count_and_a_summary_is_due_at_an_interval():
    now = [0.0]
    decisions = _Decisions(clock=lambda: now[0])
    assert decisions.note("session", 2) is True  # the first request
    assert decisions.note("none", None) is False
    now[0] = 59.0
    assert decisions.note("session", 2) is False
    now[0] = 60.0
    assert decisions.note("parent", 0) is True
    assert decisions.summary() == (
        "requests by key source: none=1, parent=1, session=2; by engine: 0=1, 2=2"
    )


def _patched_chat(knob: str):
    """A stand-in for vLLM's chat serving class, patched for the knob's value.

    Its chat call returns the DP rank that the request gets.
    """
    pc = SimpleNamespace(data_parallel_size=4)

    class Chat:
        engine_client = SimpleNamespace(vllm_config=SimpleNamespace(parallel_config=pc))

        async def _create_chat_completion(self, request, raw_request=None):
            return self._get_data_parallel_rank(raw_request)

    def header_rank(raw_request):
        if raw_request is None:
            return None
        value = raw_request.headers.get("X-data-parallel-rank")
        return None if value is None else int(value)

    _patch_chat_serving(Chat, header_rank, key_sources(knob))
    request = SimpleNamespace(messages=[{"role": "user", "content": "hi A"}])

    def rank(headers):
        raw = None
        if headers is not None:
            raw = SimpleNamespace(headers=headers, state=SimpleNamespace())
        return asyncio.run(Chat()._create_chat_completion(request, raw))

    return rank


def test_patched_chat_serving_routes_by_key_and_the_rank_header_wins(monkeypatch):
    monkeypatch.setattr(dp_session_affinity, "logger", logging.getLogger(__name__))
    rank = _patched_chat("parent,session,message")
    turn = {"X-Correlation-ID": "c1"}
    child = {"X-Dynamo-Parent-Session-ID": "p1", "X-Correlation-ID": "c1"}
    assert rank(turn) == rank_for("c1", 4)
    assert rank(child) == rank_for("p1", 4)
    assert rank({}) == rank_for("hi A", 4)
    # The header's rank differs from the rank of the session key.
    header_rank = (rank_for("c1", 4) + 1) % 4
    assert rank({"X-data-parallel-rank": str(header_rank), **turn}) == header_rank
    assert rank(None) is None
    # A request with no key of the knob stays with vLLM's balancer.
    assert _patched_chat("parent,session")({}) is None
    # The value 1 keeps the first user message as the only key.
    assert _patched_chat("1")(child) == rank_for("hi A", 4)
