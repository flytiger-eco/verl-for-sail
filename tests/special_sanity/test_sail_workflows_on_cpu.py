# Copyright © 2026 Zhejiang Runhe Cloud Intelligence Technology Co., Ltd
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
"""CPU-only contract tests for the Sail workflow infrastructure adapter."""

import ast
import copy
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("sail_workflow", ROOT / "scripts/ci/run_sail_workflow.py")
SAIL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SAIL)
# The SGLang agent-loop workflow remains local pending separate verification.
PUBLISHED_WORKFLOWS = ["e2e_ppo_trainer.yml", *(name for name in SAIL.JOB_MODELS if name != "sgl.yml")]
EARLIER_WORKFLOWS = ["e2e_ppo_trainer_megatron_sglang.yml", "e2e_ppo_trainer_megatron_sglang_2.yml"]


def workflow(name):
    return yaml.load((ROOT / ".github/workflows" / name).read_text(), Loader=yaml.BaseLoader)


class TestSailWorkflowContracts(unittest.TestCase):
    def test_published_triggers_and_jobs_match_upstream_with_test_branch(self):
        for name in PUBLISHED_WORKFLOWS:
            with self.subTest(workflow=name):
                sail_name = name.removesuffix(".yml") + "_sail.yml"
                original, adapted = workflow(name), workflow(sail_name)
                expected_trigger = copy.deepcopy(original["on"])
                for event_name, event in expected_trigger.items():
                    if event_name in ("push", "pull_request"):
                        event["branches"].append("v091-ci-test")
                    if isinstance(event, dict) and "paths" in event:
                        event["paths"] = [
                            path.replace(f".github/workflows/{name}", f".github/workflows/{sail_name}")
                            for path in event["paths"]
                        ]
                if name in (
                    "e2e_ppo_trainer_megatron_vllm.yml",
                    "e2e_ppo_trainer_megatron_vllm_2.yml",
                    "e2e_ppo_trainer_veomni_vllm.yml",
                ):
                    expected_trigger["workflow_dispatch"] = ""
                self.assertEqual(adapted["on"], expected_trigger)
                self.assertEqual(adapted["concurrency"], original["concurrency"])
                original_jobs = set(original["jobs"]) - {"setup", "cleanup"}
                self.assertEqual(set(adapted["jobs"]) - {"resolve-image"}, original_jobs)
                if name == "e2e_ppo_trainer.yml":
                    self.assertEqual(adapted["jobs"], original["jobs"])
                    continue
                self.assertEqual(original_jobs, set(SAIL.JOB_MODELS[name]))
                backend = "sglang" if name in ("sgl.yml", "reward_model_sglang.yml") else "vllm"
                self.assertEqual(adapted["jobs"]["resolve-image"]["with"]["backend"], backend)
                for job_id in original_jobs:
                    job = adapted["jobs"][job_id]
                    action = job["steps"][-1]
                    self.assertEqual(action["uses"], "./.github/actions/sail-test")
                    inputs = action["with"]
                    self.assertEqual(inputs["workflow"], name)
                    self.assertEqual(inputs["job"], job_id)
                    self.assertEqual(inputs["backend"], backend)
                    self.assertEqual(inputs["timeout-minutes"], original["jobs"][job_id]["timeout-minutes"])
                    self.assertEqual(int(job["timeout-minutes"]), int(inputs["timeout-minutes"]) + 30)
                    needs = original["jobs"][job_id]["needs"]
                    expected_needs = [
                        "resolve-image" if item == "setup" else item
                        for item in (needs if isinstance(needs, list) else [needs])
                    ]
                    actual_needs = job["needs"] if isinstance(job["needs"], list) else [job["needs"]]
                    self.assertEqual(actual_needs, expected_needs)
                    self.assertEqual(job["if"], "${{ needs.resolve-image.outputs.exists == 'true' }}")

    def test_all_upstream_test_paths_and_assertions_are_retained(self):
        pattern = r"(?:tests/|verl\.model_merger)[A-Za-z0-9_./:*?-]*"
        for name, jobs in SAIL.JOB_MODELS.items():
            for job_id in jobs:
                with self.subTest(workflow=name, job=job_id):
                    job = SAIL.load_job(ROOT, name, job_id)
                    original = "\n".join(step.get("run", "") for step in job["steps"])
                    steps = SAIL.planned_steps(job)
                    adapted = "\n".join(command for _, command in steps)
                    self.assertEqual(re.findall(pattern, adapted), re.findall(pattern, original))
                    self.assertNotIn("$UV_RUN", adapted)
                    self.assertNotIn("--ignore", adapted)
                    self.assertNotIn("torchrun --nproc_per_node=8 -m python3", adapted)
                    for _, command in steps:
                        subprocess.run(["bash", "-n"], input=command, text=True, check=True)
        moe = SAIL.load_job(ROOT, "e2e_ppo_trainer_megatron_vllm_2.yml", "e2e_ppo_trainer_megatron-moe-expert-parallel")
        fused = SAIL.planned_steps(moe)[2][1]
        for assertion in ("PIPESTATUS", "Falling back to non-fused", "set +e", 'exit "${statuses[0]}"'):
            self.assertIn(assertion, fused)

    def test_all_training_parameters_are_unchanged(self):
        # Token comparison excludes only launcher infrastructure and data preparation.
        for name, jobs in SAIL.JOB_MODELS.items():
            for job_id in jobs:
                job = SAIL.load_job(ROOT, name, job_id)
                for step in job["steps"]:
                    command = step.get("run", "")
                    if "bash tests/" not in command and "torchrun" not in command:
                        continue
                    if "--with" in command:
                        continue
                    with self.subTest(workflow=name, job=job_id, step=step.get("name")):
                        expected = command.replace("$UV_RUN ", "").replace("${UV_RUN} ", "")
                        self.assertEqual(SAIL.adapt_command(command).strip(), expected.strip())

    def test_security_and_cluster_contract(self):
        resolver = workflow("_sail_resolve_image.yml")
        gate = resolver["jobs"]["resolve-image"]["if"]
        self.assertIn("github.repository_owner == 'flytiger-eco'", gate)
        self.assertIn("github.event.pull_request.head.repo.full_name == github.repository", gate)
        self.assertEqual(set(resolver["on"]), {"workflow_call"})
        action = yaml.load((ROOT / ".github/actions/sail-test/action.yml").read_text(), Loader=yaml.BaseLoader)
        inputs = action["runs"]["steps"][0]["with"]
        self.assertEqual(inputs["cleanup_policy"], "always")
        self.assertEqual(inputs["dmesg_policy"], "on_failure")
        self.assertIn(",SAIL_IMAGE_BACKEND=", inputs["extra_env"])
        self.assertNotIn("\n", inputs["extra_env"])
        self.assertEqual(action["inputs"]["nnodes"]["default"], "0")
        self.assertEqual(action["inputs"]["nproc-per-node"]["default"], "8")
        for field in ("setup_command", "command"):
            script = re.sub(r"\$\{\{.*?\}\}", "value", inputs[field])
            subprocess.run(["bash", "-n"], input=script, text=True, check=True)

    @unittest.skipUnless(shutil.which("node"), "Node.js is required for resolver behavior tests")
    def test_resolver_reuses_test_branch_publications_and_keeps_release_fail_closed(self):
        script = workflow("_sail_resolve_image.yml")["jobs"]["resolve-image"]["steps"][-1]["with"]["script"]
        harness = r"""
const fs = require('node:fs');
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
const repo = 'flytiger-eco/verl-for-sail';
const image = 'ghcr.io/flytiger-eco/verl-for-sail@sha256:' + 'a'.repeat(64);
Object.assign(process.env, {
  EVENT_NAME: input.event, EVENT_SHA: 'current', REF_NAME: input.branch,
  PR_HEAD_SHA: input.event === 'pull_request' ? 'current' : '',
  PR_HEAD_REF: 'feature', PR_NUMBER: input.event === 'pull_request' ? '1' : '',
  PR_HEAD_REPO: repo, BASE_REPO: repo, BASE_REF: input.branch, IMAGE_BACKEND: 'vllm',
});
const result = { outputs: {}, failures: [], currentQueries: 0, scopes: [], artifacts: [] };
const run = (id, overrides = {}) => ({
  id, run_attempt: 1, head_sha: id === 9 ? 'current' : 'earlier',
  head_branch: input.branch, head_repository: { full_name: repo },
  event: input.event, pull_requests: [{ number: 1 }],
  status: 'completed', conclusion: 'success', ...overrides,
});
let downloaded;
const paginate = async (method, args) => {
  if (method === 'runs') {
    result.currentQueries++;
    return [run(9, { conclusion: input.mode === 'failed' ? 'failure' : 'success' })];
  }
  result.artifacts.push(args.run_id);
  return [{ id: args.run_id, name: 'verl-sail-vllm-image-publication-1', expired: args.run_id === 7 }];
};
paginate.iterator = async function* (method, args) {
  result.scopes.push({ branch: args.branch, status: args.status });
  yield { data: input.mode === 'missing' ? [] : [
    run(9), run(8, { head_repository: { full_name: 'untrusted/fork' } }),
    run(7, { event: 'push' }), run(6, { event: 'push' }), run(5, { event: 'push' }),
  ] };
};
const github = {
  paginate,
  rest: { actions: {
    listWorkflowRuns: 'runs', listWorkflowRunArtifacts: 'artifacts',
    downloadArtifact: async args => { downloaded = args.artifact_id; return { data: Buffer.from('archive') }; },
    getWorkflowRun: async () => { throw new Error('unexpected build polling'); },
  } },
};
const scriptRequire = name => {
  if (name === 'node:fs') return { mkdtempSync: () => '/unused', writeFileSync() {}, rmSync() {} };
  if (name === 'node:child_process') return { execFileSync: () => JSON.stringify({
    published: downloaded !== 6,
    image: input.mode === 'invalid' ? 'mutable:latest' : image,
  }) };
  return require(name);
};
const core = {
  info() {}, setOutput: (key, value) => { result.outputs[key] = value; },
  setFailed: message => { result.failures.push(message); },
};
const AsyncFunction = Object.getPrototypeOf(async function() {}).constructor;
(async () => {
  try { await new AsyncFunction('require', 'github', 'context', 'core', input.script)(
    scriptRequire, github, { repo: { owner: 'flytiger-eco', repo: 'verl-for-sail' } }, core,
  ); } catch (error) { result.error = error.message; }
  console.log(JSON.stringify(result));
})();
"""
        for branch, event, mode in (
            ("v091-ci-test", "push", "success"),
            ("v091-ci-test", "pull_request", "success"),
            ("v091-ci-test", "push", "invalid"),
            ("v091-ci-test", "push", "missing"),
            ("main", "push", "success"),
            ("main", "push", "failed"),
        ):
            with self.subTest(branch=branch, event=event, mode=mode):
                completed = subprocess.run(
                    ["node", "-e", harness],
                    input=json.dumps({"script": script, "branch": branch, "event": event, "mode": mode}),
                    text=True,
                    capture_output=True,
                    check=True,
                )
                result = json.loads(completed.stdout)
                if branch == "v091-ci-test":
                    self.assertEqual(result["currentQueries"], 0)
                    self.assertEqual(result["scopes"], [{"branch": branch, "status": "success"}])
                    if mode != "missing":
                        self.assertEqual(result["artifacts"], [7, 6, 5])
                else:
                    self.assertEqual(result["currentQueries"], 1)
                    self.assertEqual(result["scopes"], [])
                if mode == "invalid":
                    self.assertIn("invalid published image reference", result["error"])
                    self.assertEqual(result["outputs"], {})
                elif mode in ("missing", "failed"):
                    self.assertTrue(result["failures"])
                    self.assertEqual(result["outputs"], {})
                else:
                    self.assertEqual(result["failures"], [])
                    self.assertNotIn("error", result)
                    self.assertEqual(
                        result["outputs"]["image"], "ghcr.io/flytiger-eco/verl-for-sail@sha256:" + "a" * 64
                    )

    def test_earlier_image_resolvers_match_shared_selection_logic(self):
        shared = workflow("_sail_resolve_image.yml")["jobs"]["resolve-image"]["steps"][-1]["with"]["script"]
        for name in EARLIER_WORKFLOWS:
            with self.subTest(workflow=name):
                job = workflow(name.removesuffix(".yml") + "_sail.yml")["jobs"]["resolve-image"]
                script = job["steps"][-1]["with"]["script"]
                normalized = script.replace("process.env.IMAGE_BACKEND || 'sglang'", "process.env.IMAGE_BACKEND")
                self.assertEqual(normalized.strip(), shared.strip())

    def test_python_license_check_accepts_sail_headers_and_rejects_missing_headers(self):
        checker = ROOT / "tests/special_sanity/check_license.py"
        subprocess.run(
            [sys.executable, str(checker), "--directories", str(ROOT / "scripts/ci/run_sail_workflow.py"), __file__],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=True,
        )
        with tempfile.TemporaryDirectory(prefix=".sail-workflow-test-", dir=ROOT) as directory:
            unlicensed = Path(directory) / "unlicensed.py"
            unlicensed.write_text("pass\n")
            result = subprocess.run(
                [sys.executable, str(checker), "--directories", str(unlicensed)],
                cwd=ROOT,
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("does not contain license", result.stderr)

    def test_preprocessing_paths_and_outputs(self):
        for script, output in SAIL.PREPROCESS_OUTPUTS.items():
            command = f"$UV_RUN python3 examples/data_preprocess/{script}.py --local_dataset_path raw --local_dir old\n"
            adapted = SAIL.adapt_command(command)
            self.assertIn("--local_dataset_path raw", adapted)
            self.assertIn(f'--local_save_dir "${{HOME}}/data/{output}"', adapted)
            self.assertNotIn("--local_dir old", adapted)
            for split in ("train", "test"):
                self.assertIn(f'test -s "${{HOME}}/data/{output}/{split}.parquet"', adapted)

    def test_transformers_overlay_is_private(self):
        command = "$UV_RUN --with transformers==4.54.1 torchrun --nproc_per_node=8 -m pytest tests/model.py\n"
        adapted = SAIL.adapt_command(command)
        self.assertIn('pip install --no-deps --target "$overlay"', adapted)
        self.assertIn("transformers==4.54.1 tokenizers==0.21.4 huggingface-hub==0.36.2", adapted)
        self.assertIn("torchrun --nproc_per_node=8 -m pytest tests/model.py", adapted)
        self.assertNotIn("pip install torch", adapted)

    def test_future_unsupported_steps_fail_closed(self):
        for step in (
            {"uses": "unknown/action@v1"},
            {"run": "true", "if": "always()"},
            {"run": "false", "continue-on-error": "true"},
        ):
            with self.assertRaises(ValueError):
                SAIL.planned_steps({"steps": [step]})
        with self.assertRaises(ValueError):
            SAIL.adapt_command("$UV_RUN --with unknown-package pytest tests/example.py\n")

    def test_earlier_sglang_workflows_keep_trigger_paths_with_test_branch(self):
        for name in EARLIER_WORKFLOWS:
            sail_name = name.removesuffix(".yml") + "_sail.yml"
            expected = copy.deepcopy(workflow(name)["on"])
            for event in expected.values():
                event["branches"].append("v091-ci-test")
                if "paths" in event:
                    event["paths"] = [path.replace(name, sail_name) for path in event["paths"]]
            # Keep exact push/PR contracts while requiring the manual CI entry point.
            if name == "e2e_ppo_trainer_megatron_sglang.yml":
                expected["workflow_dispatch"] = ""
            self.assertEqual(workflow(sail_name)["on"], expected)

    def test_published_files_have_no_cjk_or_trailing_whitespace(self):
        files = [
            ROOT / ".github/workflows" / (name.removesuffix(".yml") + "_sail.yml")
            for name in [*PUBLISHED_WORKFLOWS, *EARLIER_WORKFLOWS]
        ]
        files += [
            ROOT / ".github/workflows/_sail_resolve_image.yml",
            ROOT / ".github/actions/sail-test/action.yml",
            ROOT / "scripts/ci/run_sail_workflow.py",
            ROOT / "tests/special_sanity/check_license.py",
            Path(__file__),
        ]
        for path in files:
            text = path.read_text()
            self.assertIsNone(re.search(r"[\u3400-\u9fff]", text), str(path))
            self.assertTrue(text.endswith("\n"), str(path))
            self.assertTrue(all(line == line.rstrip() for line in text.splitlines()), str(path))
            for line in text.splitlines():
                if line.lstrip().startswith("#"):
                    self.assertIsNone(re.search(r"(?i)ppu\s*1\.[05]|\bzw-[\w-]+", line), str(path))


class TestSailRuntime(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix=".sail-workflow-test-", dir=ROOT)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def model(self, relative="model"):
        model = self.root / relative
        model.mkdir(parents=True)
        (model / "config.json").write_text("{}")
        return model

    def test_weight_preflight_validates_selected_format_and_shards(self):
        model = self.model()
        with self.assertRaises(ValueError):
            SAIL.check_model(model)
        SAIL.check_model(model, weights=False)
        (model / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "shard.safetensors"}}))
        with self.assertRaises(ValueError):
            SAIL.check_model(model)
        (model / "shard.safetensors").write_bytes(b"weights")
        SAIL.check_model(model)
        (model / "pytorch_model.bin.index.json").write_text("{}")
        SAIL.check_model(model)
        (model / "shard.safetensors").write_bytes(b"")
        with self.assertRaises(ValueError):
            SAIL.check_model(model)

    def test_invalid_weight_index_cannot_escape_model_directory(self):
        for shard in ("../escape", "/absolute", {"invalid": "value"}):
            model = self.model(str(len(list(self.root.iterdir()))))
            (model / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": shard}}))
            with self.assertRaises(ValueError):
                SAIL.check_model(model)

    def test_model_root_stays_writable_and_nas_is_unchanged(self):
        nas = self.root / "nas"
        for rel in SAIL.JOB_MODELS["model.yml"]["model_engine"]:
            model = self.model("nas/" + rel)
            (model / "model.safetensors").write_bytes(b"weights")
        home = self.root / "home"
        job = SAIL.load_job(ROOT, "model.yml", "model_engine")
        env = {"HOME": str(home), "NAS_MODELS_ROOT": str(nas)}
        SAIL.provision_assets(ROOT, "model.yml", "model_engine", job, env)
        SAIL.provision_assets(ROOT, "model.yml", "model_engine", job, env)
        self.assertFalse((home / "models").is_symlink())
        (home / "models/test_model").mkdir()
        self.assertFalse((nas / "test_model").exists())
        ref = home / ".cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B/refs/main"
        snapshot = ref.parents[1] / "snapshots" / ref.read_text()
        self.assertEqual((snapshot / "config.json").read_text(), "{}")

    def test_preexisting_assets_are_not_overwritten(self):
        source = self.model()
        target = self.root / "target"
        target.mkdir()
        with self.assertRaises(ValueError):
            SAIL.link_asset(source, target)

    def test_steps_have_fresh_shells_but_shared_files_and_successful_exit_continues(self):
        env = dict(os.environ, RUNNER_TEMP=str(self.root / "temp"))
        steps = [
            ("first", "export SAIL_STEP_LOCAL=present\nprintf checkpoint > checkpoint\nexit 0\n"),
            ("second", 'test -z "${SAIL_STEP_LOCAL:-}"\ntest -s checkpoint\nprintf complete > done\n'),
        ]
        SAIL.execute_steps(self.root, steps, env)
        self.assertEqual((self.root / "done").read_text(), "complete")

    def test_failure_and_pipefail_do_not_run_later_steps(self):
        env = dict(os.environ, RUNNER_TEMP=str(self.root / "temp"))
        with self.assertRaises(subprocess.CalledProcessError):
            SAIL.execute_steps(self.root, [("failure", "false | true\n"), ("later", "touch later\n")], env)
        self.assertFalse((self.root / "later").exists())

    def test_sgl_single_pod_matches_resolved_upstream_resource_requirements(self):
        trainer = yaml.load((ROOT / "verl/trainer/config/ppo_trainer.yaml").read_text(), Loader=yaml.BaseLoader)
        rollout = yaml.load((ROOT / "verl/trainer/config/rollout/rollout.yaml").read_text(), Loader=yaml.BaseLoader)
        self.assertEqual(trainer["trainer"]["n_gpus_per_node"], "8")
        self.assertEqual(trainer["trainer"]["nnodes"], "1")
        self.assertEqual(rollout["n_gpus_per_node"], "${oc.select:trainer.n_gpus_per_node,8}")
        source = ROOT / "tests/experimental/agent_loop/test_standalone_rollout.py"
        tree = ast.parse(source.read_text())
        fixture = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "init_config")
        settings = {
            ast.unparse(node.targets[0]): ast.literal_eval(node.value)
            for node in fixture.body
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
        }
        cards, nodes = settings["config.trainer.n_gpus_per_node"], settings["config.trainer.nnodes"]
        self.assertEqual((cards, nodes), (4, 2))
        self.assertEqual(cards * nodes, 8)
        replica = (ROOT / "verl/workers/rollout/replica.py").read_text()
        self.assertIn("self.gpus_per_replica_node = min(gpus_per_node, self.world_size)", replica)
        self.assertIn("self.nnodes = self.world_size // self.gpus_per_replica_node", replica)
        for tp_size in (2, 4):
            self.assertEqual(tp_size // min(cards, tp_size), 1)

    def test_upstream_ray_lifecycle_is_not_replaced_by_external_cluster(self):
        command = "ray stop --force\nROLLOUT_NAME=sglang python3 -m pytest -svvv tests/experimental/agent_loop\n"
        env = {"RUNNER_TEMP": str(self.root / "temp")}
        with patch.object(SAIL.subprocess, "run") as run:
            SAIL.execute_steps(self.root, [("upstream", command)], env)
        run.assert_called_once()
        self.assertEqual(run.call_args.args[0][-1], command)
        self.assertNotIn("RAY_ADDRESS", run.call_args.kwargs["env"])

    def test_dataset_asset_supports_both_nas_layouts(self):
        for layout in ("models/hf_data", "hf_data"):
            with self.subTest(layout=layout):
                asset_root = self.root / layout.replace("/", "-")
                models = asset_root / "models"
                models.mkdir(parents=True)
                dataset = asset_root / layout / "gsm8k"
                dataset.mkdir(parents=True)
                self.assertEqual(SAIL.dataset_asset(models, "gsm8k"), dataset)
        with self.assertRaises(ValueError):
            SAIL.dataset_asset(self.root, "missing")


if __name__ == "__main__":
    unittest.main()
