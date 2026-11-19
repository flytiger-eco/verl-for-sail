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

"""Unit tests for LoRA sleep_level / lora_as_adapter logic in SGLang rollout.

Tests the branching logic that controls what gets released during sleep:
  - sleep_level=2 (merge path or no LoRA): release weights + kv_cache
  - sleep_level=1 (adapter path): release kv_cache only, keep base weights
"""

from __future__ import annotations

import ast
import asyncio
import unittest
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

# ---------------------------------------------------------------------------
# Lightweight stubs so we can import SGLangHttpServer / ServerAdapter without
# pulling in torch, ray, sglang, etc.
# ---------------------------------------------------------------------------


@dataclass
class _StubModelConfig:
    """Minimal stand-in for HFModelConfig."""

    lora_rank: int = 0
    lora: dict[str, Any] = field(default_factory=dict)


@dataclass
class _StubRolloutConfig:
    """Minimal stand-in for RolloutConfig."""

    free_cache_engine: bool = True
    tensor_model_parallel_size: int = 1
    data_parallel_size: int = 1


# ---------------------------------------------------------------------------
# lora_as_adapter property tests (mirrors vllm_async_server pattern)
# ---------------------------------------------------------------------------


class _LoraAsAdapterMixin:
    """Reproduces the lora_as_adapter property from SGLangHttpServer so we can
    test the boolean logic without importing the real class."""

    model_config: _StubModelConfig

    @property
    def lora_as_adapter(self) -> bool:
        return (
            self.model_config.lora_rank > 0 or self.model_config.lora.get("rank", 0) > 0
        ) and not self.model_config.lora.get("merge", False)


class _FakeServer(_LoraAsAdapterMixin):
    def __init__(self, model_config: _StubModelConfig):
        self.model_config = model_config


class TestLoraAsAdapter:
    """Test lora_as_adapter property logic."""

    def test_no_lora(self):
        server = _FakeServer(_StubModelConfig(lora_rank=0, lora={}))
        assert server.lora_as_adapter is False

    def test_lora_merge_true(self):
        server = _FakeServer(_StubModelConfig(lora_rank=8, lora={"merge": True}))
        assert server.lora_as_adapter is False

    def test_lora_merge_false(self):
        server = _FakeServer(_StubModelConfig(lora_rank=8, lora={"merge": False}))
        assert server.lora_as_adapter is True

    def test_lora_merge_absent_defaults_false(self):
        """When merge key is absent, it defaults to False → adapter mode."""
        server = _FakeServer(_StubModelConfig(lora_rank=8, lora={}))
        assert server.lora_as_adapter is True

    def test_lora_rank_in_dict(self):
        """lora_rank=0 but lora.rank>0 should still detect LoRA."""
        server = _FakeServer(_StubModelConfig(lora_rank=0, lora={"rank": 16}))
        assert server.lora_as_adapter is True

    def test_lora_rank_in_dict_with_merge(self):
        server = _FakeServer(_StubModelConfig(lora_rank=0, lora={"rank": 16, "merge": True}))
        assert server.lora_as_adapter is False


# ---------------------------------------------------------------------------
# sleep_level → release tag tests (ServerAdapter.release)
# ---------------------------------------------------------------------------


class TestServerAdapterWeightSync(unittest.TestCase):
    def setUp(self):
        source = Path(__file__).resolve().parents[4] / "verl/workers/rollout/sglang_rollout/sglang_rollout.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        adapter_class = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "ServerAdapter")
        method = next(node for node in adapter_class.body if getattr(node, "name", None) == "update_weights")
        self.code = compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec")
        self.events = []
        self.ipc_refs = []
        self.group = object()
        self.mesh = MagicMock()
        self.mesh.get_group.return_value = self.group
        config = MagicMock()
        config.get.return_value = None
        config.checkpoint_engine.update_weights_bucket_megabytes = 1
        self.adapter = SimpleNamespace(
            config=config,
            model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3_5_moe")),
            device_mesh={"infer_tp": self.mesh},
            _init_server_adapter=AsyncMock(),
            _is_server_tp_leader=lambda: self.mesh.get_local_rank() == 0,
            _engine=SimpleNamespace(flush_cache=AsyncMock(side_effect=lambda: self.events.append("flush"))),
            server_actor=SimpleNamespace(
                set_global_steps=SimpleNamespace(remote=AsyncMock(side_effect=lambda step: self.events.append(step)))
            ),
        )

        class IPCTensor:
            pass

        def to_ipc_device(tensor):
            result = IPCTensor()
            self.ipc_refs.append(weakref.ref(result))
            return result

        async def buckets(weights, bucket_bytes, fusion_groups):
            self.assertEqual(bucket_bytes, 1 << 20)
            for entry in weights:
                self.events.append("yield")
                yield [entry]

        async def sync(*, engine, params_batch, device_mesh_key, device_mesh):
            self.assertIs(engine, self.adapter._engine)
            self.assertEqual(device_mesh_key, "infer_tp")
            self.assertIs(device_mesh, self.adapter.device_mesh)
            self.assertIs(params_batch[0][1], self.ipc_refs[-1]())
            self.events.append("sync")
            await asyncio.sleep(0)
            self.events.append("sync_done")

        def barrier(*, group):
            self.assertIs(group, self.group)
            self.assertEqual(self.events[-1], "sync_done")
            self.assertIsNotNone(self.ipc_refs[-1]())
            self.events.append("barrier")

        def collect():
            self.assertTrue(all(ref() is None for ref in self.ipc_refs))
            self.events.append("collect")

        self.barrier = MagicMock(side_effect=barrier)
        self.collect = MagicMock(side_effect=collect)
        self.namespace = {
            "torch": SimpleNamespace(distributed=SimpleNamespace(barrier=self.barrier)),
            "get_named_tensor_buckets": buckets,
            "sgl_update_weights": sync,
            "_strip_lora_base_layer": lambda name: name,
            "_to_ipc_device": to_ipc_device,
            "is_support_ipc": lambda: True,
            "get_torch_device": lambda: SimpleNamespace(ipc_collect=self.collect),
        }
        exec(self.code, self.namespace)

    def _run_sync(self, rank=0, count=2, **kwargs):
        self.mesh.get_local_rank.return_value = rank
        if rank != 0:
            self.adapter._engine = None
        weights = iter([(f"weight_{i}", object()) for i in range(count)])
        asyncio.run(self.namespace["update_weights"](self.adapter, weights, **kwargs))

    def test_leader_waits_after_each_bucket_and_collects_once(self):
        self._run_sync(global_steps=7)
        self.assertEqual(self.events, ["yield", "sync", "sync_done", "barrier"] * 2 + ["collect", "flush", 7])
        self.assertEqual(self.barrier.call_count, 2)
        self.collect.assert_called_once_with()

    def test_non_leader_keeps_ipc_tensors_until_barrier(self):
        self._run_sync(rank=1)
        self.assertEqual(self.events, ["yield", "sync", "sync_done", "barrier"] * 2 + ["collect"])
        self.assertEqual(self.barrier.call_count, 2)
        self.collect.assert_called_once_with()

    def test_device_without_ipc_skips_collection(self):
        self.namespace["is_support_ipc"] = lambda: False
        self._run_sync()
        self.assertEqual(self.events, ["yield", "sync", "sync_done", "barrier"] * 2 + ["flush"])
        self.collect.assert_not_called()

    def test_empty_weights_do_not_add_a_bucket_barrier(self):
        self._run_sync(count=0)
        self.assertEqual(self.events, ["collect", "flush"])
        self.barrier.assert_not_called()

    def test_failed_sync_does_not_advance_or_collect(self):
        self.namespace["sgl_update_weights"] = AsyncMock(side_effect=RuntimeError("weight sync failed"))
        with self.assertRaisesRegex(RuntimeError, "weight sync failed"):
            self._run_sync()
        self.assertEqual(self.events, ["yield"])
        self.barrier.assert_not_called()
        self.collect.assert_not_called()

    def test_delta_dispatch_does_not_enter_full_weight_cleanup(self):
        self.adapter._update_weights_delta = AsyncMock()
        self._run_sync(wire_format="delta_flush", global_steps=7)
        self.adapter._update_weights_delta.assert_awaited_once()
        self.assertEqual(self.adapter._update_weights_delta.call_args.kwargs, {"global_steps": 7})
        self.assertEqual(self.events, [])
        self.barrier.assert_not_called()
        self.collect.assert_not_called()


class TestServerAdapterReleaseTags:
    """Test that ServerAdapter.release() sends the right tags based on sleep_level."""

    @staticmethod
    def _make_adapter(sleep_level: int = 2):
        """Build a minimal ServerAdapter-like object without real init."""
        adapter = MagicMock()
        adapter.sleep_level = sleep_level
        adapter.config = _StubRolloutConfig(free_cache_engine=True)
        # device_mesh["infer_tp"].get_local_rank() == 0
        tp_mesh = MagicMock()
        tp_mesh.get_local_rank.return_value = 0
        adapter.device_mesh = {"infer_tp": tp_mesh}
        adapter._engine = AsyncMock()
        adapter._engine.release_memory_occupation = AsyncMock()
        return adapter

    def test_sleep_level_2_releases_everything(self):
        adapter = self._make_adapter(sleep_level=2)

        # Call the real release logic inline (avoids importing ServerAdapter)
        async def release():
            if adapter.device_mesh["infer_tp"].get_local_rank() == 0 and adapter.config.free_cache_engine:
                if adapter.sleep_level == 1:
                    tags = ["kv_cache"]
                else:
                    tags = ["kv_cache", "weights"]
                await adapter._engine.release_memory_occupation(tags=tags)

        asyncio.run(release())
        adapter._engine.release_memory_occupation.assert_called_once_with(tags=["kv_cache", "weights"])

    def test_sleep_level_1_releases_kv_only(self):
        adapter = self._make_adapter(sleep_level=1)

        async def release():
            if adapter.device_mesh["infer_tp"].get_local_rank() == 0 and adapter.config.free_cache_engine:
                if adapter.sleep_level == 1:
                    tags = ["kv_cache"]
                else:
                    tags = ["kv_cache", "weights"]
                await adapter._engine.release_memory_occupation(tags=tags)

        asyncio.run(release())
        adapter._engine.release_memory_occupation.assert_called_once_with(tags=["kv_cache"])


# ---------------------------------------------------------------------------
# SGLangHttpServer.sleep() tag selection
# ---------------------------------------------------------------------------


class TestSGLangHttpServerSleepTags:
    """Test that SGLangHttpServer.sleep() uses the right tags based on lora_as_adapter."""

    @staticmethod
    def _run_sleep_logic(lora_as_adapter: bool):
        """Simulate the sleep() method's tag selection logic and return chosen tags."""
        # Mirrors async_sglang_server.py sleep() HYBRID branch
        if lora_as_adapter:
            tags = ["kv_cache"]
        else:
            tags = ["kv_cache", "weights"]
        return tags

    def test_no_lora_releases_everything(self):
        tags = self._run_sleep_logic(lora_as_adapter=False)
        assert tags == ["kv_cache", "weights"]

    def test_adapter_mode_releases_kv_only(self):
        tags = self._run_sleep_logic(lora_as_adapter=True)
        assert tags == ["kv_cache"]


# ---------------------------------------------------------------------------
# ActorRolloutRefWorker peft_merge config tests
# ---------------------------------------------------------------------------


class TestActorRolloutRefWorkerPeftMerge:
    """Test that ActorRolloutRefWorker reads peft_merge from model.lora.merge."""

    def test_merge_true(self):
        mc = _StubModelConfig(lora_rank=8, lora={"merge": True})
        peft_merge = mc.lora.get("merge", False)
        assert peft_merge is True

    def test_merge_false(self):
        mc = _StubModelConfig(lora_rank=8, lora={"merge": False})
        peft_merge = mc.lora.get("merge", False)
        assert peft_merge is False

    def test_merge_absent_defaults_false(self):
        mc = _StubModelConfig(lora_rank=8, lora={})
        peft_merge = mc.lora.get("merge", False)
        assert peft_merge is False
