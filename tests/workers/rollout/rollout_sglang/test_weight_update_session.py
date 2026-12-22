# Copyright 2026 Zhejiang Runhe Cloud Intelligence Technology Co., Ltd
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

"""Regression tests for SGLang's weight update session protocol."""

from unittest.mock import AsyncMock, Mock, call

import pytest
from sglang.srt.entrypoints.EngineBase import EngineBase

from verl.workers.rollout.sglang_rollout import sglang_rollout as rollout
from verl.workers.rollout.sglang_rollout.http_server_engine import (
    AsyncHttpServerAdapter,
    HttpServerAdapter,
    weight_update_session,
)


def test_sync_session_endpoints():
    engine = HttpServerAdapter.__new__(HttpServerAdapter)
    engine._make_request = Mock()
    engine.begin_weight_update("target")
    engine.end_weight_update()
    assert engine._make_request.call_args_list == [
        call("begin_weight_update", {"selector": "target"}),
        call("end_weight_update"),
    ]


@pytest.fixture
def engine(monkeypatch):
    # Exercise the new protocol even when the local SGLang predates sessions.
    monkeypatch.setattr(EngineBase, "begin_weight_update", Mock(), raising=False)
    client = AsyncHttpServerAdapter.__new__(AsyncHttpServerAdapter)
    client._make_async_request = AsyncMock()
    client.flush_cache = AsyncMock()
    return client


@pytest.mark.asyncio
async def test_session_closes_on_error(engine):
    with pytest.raises(RuntimeError, match="transfer failed"):
        async with weight_update_session(engine):
            raise RuntimeError("transfer failed")
    assert engine._make_async_request.await_args_list == [
        call("begin_weight_update", {"selector": "all"}),
        call("end_weight_update"),
    ]


@pytest.mark.asyncio
async def test_no_end_if_begin_fails(engine):
    engine._make_async_request.side_effect = RuntimeError("begin failed")
    with pytest.raises(RuntimeError, match="begin failed"):
        async with weight_update_session(engine):
            pytest.fail("unexpected transfer")
    engine._make_async_request.assert_awaited_once_with("begin_weight_update", {"selector": "all"})


@pytest.mark.asyncio
async def test_nonleader_and_legacy_sessions(engine, monkeypatch):
    async with weight_update_session(None):
        pass
    monkeypatch.delattr(EngineBase, "begin_weight_update")
    async with weight_update_session(engine):
        pass
    engine._make_async_request.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("delta", [False, True])
async def test_one_session_for_multiple_buckets(engine, monkeypatch, delta):
    adapter = rollout.ServerAdapter.__new__(rollout.ServerAdapter)
    adapter._engine = engine
    adapter._pd_role = None
    adapter.config = Mock()
    adapter.config.checkpoint_engine.update_weights_bucket_megabytes = 1
    adapter.model_config = Mock()
    adapter.device_mesh = {"infer_tp": Mock()}
    adapter.device_mesh["infer_tp"].get_local_rank.return_value = 0
    adapter.device_mesh["infer_tp"].size.return_value = 1
    monkeypatch.setattr(rollout, "_uses_quantized_refit", lambda *_: False)

    async def buckets(*args, **kwargs):
        yield [("a", 1)]
        yield [("b", 2)]

    async def send(params, *args, **kwargs):
        await engine._make_async_request("bucket", params)

    monkeypatch.setattr(rollout, "get_named_tensor_buckets", buckets)
    adapter._send_weight_bucket = send
    adapter._update_weights_delta_flush = AsyncMock(side_effect=send)
    if delta:
        await adapter.update_weights([([("a", 1)], False), ([("b", 2)], True)], wire_format="delta_flush")
    else:
        await adapter.update_weights(iter([("a", 1), ("b", 2)]))

    assert engine._make_async_request.await_args_list == [
        call("begin_weight_update", {"selector": "all"}),
        call("bucket", [("a", 1)]),
        call("bucket", [("b", 2)]),
        call("end_weight_update"),
    ]
    if delta:
        # Delta transfer carries cache invalidation on the final flush.
        assert adapter._update_weights_delta_flush.await_args_list == [
            call([("a", 1)], flush_cache=False),
            call([("b", 2)], flush_cache=True),
        ]
        engine.flush_cache.assert_not_awaited()
    else:
        engine.flush_cache.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_failed_http_update_releases_tp_peers(engine, monkeypatch):
    adapter = rollout.ServerAdapter.__new__(rollout.ServerAdapter)
    adapter._engine = engine
    mesh = Mock()
    mesh.size.return_value = 2
    adapter.device_mesh = {"infer_tp": mesh}
    barrier = Mock()
    monkeypatch.setattr(rollout.torch.distributed, "barrier", barrier)
    monkeypatch.setattr(rollout, "sgl_update_weights", AsyncMock(side_effect=RuntimeError("rejected")))
    with pytest.raises(RuntimeError, match="rejected"):
        await adapter._send_weight_bucket([], None)
    barrier.assert_called_once_with(group=mesh.get_group())
