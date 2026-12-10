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
``sha1(first user message) % data_parallel_size``: the first user message is
fixed for a conversation and differs between conversations, and the mapping
needs no state, so every API server process routes a conversation to the same
engine. The header, when present, still wins.

The cost is balance: conversations spread by hash, not by load.
"""

import hashlib
import json
import os

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_STATE_ATTR = "tpu_dp_session_rank"


def enabled() -> bool:
    return os.environ.get("VLLM_TPU_DP_SESSION_AFFINITY", "0") not in ("", "0")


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


def rank_for(key: str, dp_size: int) -> int:
    digest = hashlib.sha1(key.encode("utf-8", "surrogatepass")).digest()
    return int.from_bytes(digest[:8], "big") % dp_size


def _dp_size(serving) -> int:
    client = getattr(serving, "engine_client", None)
    config = getattr(client, "vllm_config", None)
    size = getattr(getattr(config, "parallel_config", None), "data_parallel_size", 1)
    return size if isinstance(size, int) else 1


def install() -> None:
    if not enabled():
        return
    from vllm.entrypoints.generate.base.serving import GenerateBaseServing
    from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat

    if getattr(OpenAIServingChat, "_tpu_dp_session_affinity", False):
        return

    header_rank = GenerateBaseServing._get_data_parallel_rank

    def _get_data_parallel_rank(raw_request):
        rank = header_rank(raw_request)
        if rank is None and raw_request is not None:
            rank = getattr(raw_request.state, _STATE_ATTR, None)
        return rank

    orig_create = OpenAIServingChat._create_chat_completion

    async def _create_chat_completion(self, request, raw_request=None):
        if raw_request is not None:
            dp = _dp_size(self)
            key = session_key(getattr(request, "messages", None))
            if dp > 1 and key is not None:
                setattr(raw_request.state, _STATE_ATTR, rank_for(key, dp))
        return await orig_create(self, request, raw_request)

    OpenAIServingChat._get_data_parallel_rank = staticmethod(_get_data_parallel_rank)
    OpenAIServingChat._create_chat_completion = _create_chat_completion
    OpenAIServingChat._tpu_dp_session_affinity = True
    logger.info(
        "DP session affinity on (pid %d): chat requests without an "
        "X-data-parallel-rank header go to engine sha1(first user message) %% DP.",
        os.getpid(),
    )
