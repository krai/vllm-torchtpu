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
"""Opt-in DP session affinity for chat requests (VLLM_TPU_DP_SESSION_AFFINITY).

Each DP engine keeps its own prefix cache, and vLLM's DP balancer picks the
least-loaded engine per request, so a multi-turn conversation's next turn
lands on another engine (and misses the cache) most of the time. With the knob
on, a chat request with no ``X-data-parallel-rank`` header goes to the engine
``sha1(key) % data_parallel_size``: the key is fixed for a conversation and
differs between conversations, and the mapping needs no state, so every API
server process routes a conversation to the same engine. The header, when
present, still wins.

The knob's value selects the key. ``1`` is the first user message. A
comma-separated list names the key sources, and the first source that a
request has gives the key:

- ``parent``: the ``X-Dynamo-Parent-Session-ID`` header. A subagent
  conversation then goes to the engine of its parent conversation.
- ``session``: the ``X-Session-ID`` header, else ``X-Correlation-ID``.
- ``header:<name>``: another request header.
- ``message``: the first user message.

For example ``parent,session,message``. A header value is hashed as it is, so
a parent ID and the session ID of that parent give the same engine.

The cost is balance: conversations spread by hash, not by load.
"""

import hashlib
import json
import os
import time
from collections import Counter
from collections.abc import Callable, Mapping
from typing import Any

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_KNOB = "VLLM_TPU_DP_SESSION_AFFINITY"
_STATE_ATTR = "tpu_dp_session_rank"
_RANK_HEADER = "X-data-parallel-rank"
_MESSAGE = "message"
# Knob values that only switch the affinity on: the key is the message.
_ON_VALUES = frozenset({"1", "true", "yes", "on"})
_HEADER_PREFIX = "header:"
_HEADER_SOURCES = {
    "parent": ("X-Dynamo-Parent-Session-ID",),
    "session": ("X-Session-ID", "X-Correlation-ID"),
}
# Seconds between two summary log lines of one API server process.
_SUMMARY_INTERVAL_S = 60.0

# A key source: its label, and the request headers that it reads in order.
KeySource = tuple[str, tuple[str, ...]]


def enabled() -> bool:
    return envs.VLLM_TPU_DP_SESSION_AFFINITY not in ("", "0")


def key_sources(value: str | None = None) -> tuple[KeySource, ...]:
    """The key sources of the knob's value, in the order of use."""
    if value is None:
        value = envs.VLLM_TPU_DP_SESSION_AFFINITY
    if value.strip() in ("", "0"):
        return ()
    if value.strip().lower() in _ON_VALUES:
        return ((_MESSAGE, ()),)
    sources: list[KeySource] = []
    for item in value.split(","):
        label = item.strip()
        low = label.lower()
        name = label[len(_HEADER_PREFIX) :].strip()
        if low == _MESSAGE:
            sources.append((_MESSAGE, ()))
        elif low in _HEADER_SOURCES:
            sources.append((low, _HEADER_SOURCES[low]))
        elif low.startswith(_HEADER_PREFIX) and name:
            sources.append((_HEADER_PREFIX + name, (name,)))
        else:
            raise ValueError(
                f"{_KNOB}={value!r}: unknown key source {label!r}. Use 1, or a "
                "comma-separated list of parent, session, message and "
                "header:<name>."
            )
    return tuple(sources)


def session_key(messages) -> str | None:
    """The first user message's content, as a stable string, or None."""
    for m in messages or ():
        role = m.get("role") if isinstance(m, dict) else getattr(m, "role", None)
        if role != "user":
            continue
        content = m.get("content") if isinstance(m, dict) else getattr(m, "content", None)
        if content is None:
            return None
        if not isinstance(content, str):
            content = json.dumps(content, sort_keys=True, default=str)
        return content
    return None


def affinity_key(
    sources: tuple[KeySource, ...], headers: Mapping[str, str] | None, messages
) -> tuple[str, str] | None:
    """The key of the first source that the request has, with its label."""
    for label, names in sources:
        if label == _MESSAGE:
            key = session_key(messages)
        elif headers is None:
            key = None
        else:
            key = next((v for v in map(headers.get, names) if v), None)
        if key is not None:
            return label, key
    return None


def rank_for(key: str, dp_size: int) -> int:
    digest = hashlib.sha1(key.encode("utf-8", "surrogatepass")).digest()
    return int.from_bytes(digest[:8], "big") % dp_size


def _dp_size(serving) -> int:
    client = getattr(serving, "engine_client", None)
    config = getattr(client, "vllm_config", None)
    size = getattr(getattr(config, "parallel_config", None), "data_parallel_size", 1)
    return size if isinstance(size, int) else 1


class _Decisions:
    """Counts the routing decisions of one API server process, for its log."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._last: float | None = None
        self.by_source: Counter[str] = Counter()
        self.by_rank: Counter[int] = Counter()

    def note(self, label: str, rank: int | None) -> bool:
        """Counts one request. True when a summary line is due: at the first
        request, then at most once per ``_SUMMARY_INTERVAL_S``."""
        self.by_source[label] += 1
        if rank is not None:
            self.by_rank[rank] += 1
        now = self._clock()
        if self._last is not None and now - self._last < _SUMMARY_INTERVAL_S:
            return False
        self._last = now
        return True

    def summary(self) -> str:
        sources = ", ".join(f"{k}={v}" for k, v in sorted(self.by_source.items()))
        ranks = ", ".join(f"{k}={v}" for k, v in sorted(self.by_rank.items()))
        return f"requests by key source: {sources}; by engine: {ranks or 'none'}"


def _patch_chat_serving(
    chat_cls: Any,
    header_rank: Callable[[Any], int | None],
    sources: tuple[KeySource, ...],
) -> None:
    decisions = _Decisions()

    def _get_data_parallel_rank(raw_request):
        rank = header_rank(raw_request)
        if rank is None and raw_request is not None:
            rank = getattr(raw_request.state, _STATE_ATTR, None)
        return rank

    orig_create = chat_cls._create_chat_completion

    def _route(request, raw_request, dp: int) -> None:
        # With the rank header, vLLM takes the engine from it.
        label, rank = "rank-header", None
        if raw_request.headers.get(_RANK_HEADER) is None:
            messages = getattr(request, "messages", None)
            choice = affinity_key(sources, raw_request.headers, messages)
            if choice is None:
                label = "none"
            else:
                label, rank = choice[0], rank_for(choice[1], dp)
                setattr(raw_request.state, _STATE_ATTR, rank)
        if decisions.note(label, rank):
            logger.info(
                "DP session affinity (pid %d): %s", os.getpid(), decisions.summary()
            )

    async def _create_chat_completion(self, request, raw_request=None):
        if raw_request is not None:
            dp = _dp_size(self)
            if dp > 1:
                _route(request, raw_request, dp)
        return await orig_create(self, request, raw_request)

    chat_cls._get_data_parallel_rank = staticmethod(_get_data_parallel_rank)
    chat_cls._create_chat_completion = _create_chat_completion
    chat_cls._tpu_dp_session_affinity = True


def install() -> None:
    if not enabled():
        return
    from vllm.entrypoints.generate.base.serving import GenerateBaseServing
    from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat

    if getattr(OpenAIServingChat, "_tpu_dp_session_affinity", False):
        return

    sources = key_sources()
    header_rank = GenerateBaseServing._get_data_parallel_rank
    _patch_chat_serving(OpenAIServingChat, header_rank, sources)
    logger.info(
        "DP session affinity on (pid %d): chat requests without an "
        "X-data-parallel-rank header go to engine sha1(key) %% DP. Key sources, in "
        "order: %s.",
        os.getpid(),
        ", ".join(label for label, _ in sources),
    )
