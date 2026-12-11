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
"""Execute upstream workflow run steps on Sail without duplicating test matrices.

Only execution infrastructure is adapted: uv, dependency installation, NAS paths,
preprocessing outputs. Upstream Ray lifecycle commands are retained. Test commands,
arguments, ordering and assertions come from the checked-out upstream workflow.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

RM = "Skywork/Skywork-Reward-V2-Llama-3.2-1B"
QWEN_BASE = "Qwen/Qwen2.5-0.5B"
QWEN_INSTRUCT = "Qwen/Qwen2.5-0.5B-Instruct"
REWARD_MODELS = (QWEN_INSTRUCT, "Qwen/Qwen2.5-1.5B-Instruct", RM)
# Explicit asset requirements fail closed when a new upstream job is introduced.
JOB_MODELS = {
    "e2e_ppo_trainer_megatron_vllm.yml": {
        "e2e_ppo_trainer_megatron-deepseek": ("deepseek-ai/deepseek-coder-1.3b-instruct", RM),
        "e2e_ppo_trainer_megatron-qwen3": ("Qwen/Qwen3-0.6B", RM),
    },
    "e2e_ppo_trainer_megatron_vllm_2.yml": {
        "e2e_ppo_trainer_megatron-moe-expert-parallel": ("Qwen/Qwen3-30B-A3B-Instruct-2507", RM),
        "e2e_ppo_trainer_fsdp_vllm": (QWEN_BASE,),
        "e2e_ppo_trainer_fsdp-qwen3_5-2b": ("Qwen/Qwen3.5-2B",),
    },
    "e2e_ppo_trainer_veomni_vllm.yml": {
        "e2e_ppo_trainer_veomni_vllm": (QWEN_INSTRUCT, "Qwen/Qwen3-VL-2B-Instruct"),
    },
    "reward_model_vllm.yml": {"reward_model_vllm": REWARD_MODELS},
    "reward_model_sglang.yml": {"reward_model_sglang": REWARD_MODELS},
    "model.yml": {
        "model_rmpad": (QWEN_INSTRUCT,),
        "model_rmpad_fsdp2_unstable": (QWEN_INSTRUCT,),
        "model_engine": (QWEN_BASE, QWEN_INSTRUCT, "HuggingFaceTB/SmolLM2-135M-Instruct"),
    },
    "e2e_v1_separate_async.yml": {
        "e2e_v1_separate_async_fsdp2": (QWEN_INSTRUCT,),
        "e2e_v1_separate_async_megatron": (QWEN_INSTRUCT,),
    },
    "e2e_v1_separate_async_opd.yml": {
        "e2e_v1_separate_async_opd_megatron": (
            "Qwen/Qwen3-VL-2B-Instruct",
            "Qwen/Qwen3-4B-Instruct-2507",
            "Qwen/Qwen3-VL-4B-Instruct",
        ),
    },
    "e2e_sft_llm.yml": {"e2e_sft_llm": (QWEN_INSTRUCT, QWEN_BASE)},
    "e2e_sft_vlm.yml": {"e2e_sft_vlm": ("Qwen/Qwen3-VL-2B-Instruct",)},
    "sgl.yml": {
        "sgl": ("Qwen/Qwen3-0.6B", "Qwen/Qwen3.5-2B", "Qwen/Qwen2.5-1.5B-Instruct"),
        "sgl_checkpoint_engine": ("Qwen/Qwen3-VL-2B-Instruct",),
    },
}
PREPROCESS_OUTPUTS = {
    "gsm8k": "gsm8k",
    "gsm8k_multiturn_sft": "gsm8k_sft",
    "geo3k": "geo3k",
    "pokemon": "pokemon-gpt4o-captions",
}


def load_job(root, workflow, job_id):
    if workflow not in JOB_MODELS or job_id not in JOB_MODELS[workflow]:
        raise ValueError(f"Unsupported Sail workflow job: {workflow}/{job_id}")
    data = yaml.load((root / ".github/workflows" / workflow).read_text(), Loader=yaml.BaseLoader)
    return data["jobs"][job_id]


def require_file(path):
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Missing or empty model/dataset asset: {path}")


def check_model(model_dir, weights=True):
    require_file(model_dir / "config.json")
    if not weights:
        return
    formats = ("model.safetensors", "model.safetensors.index.json", "pytorch_model.bin", "pytorch_model.bin.index.json")
    for name in formats:
        path = model_dir / name
        if not path.is_file():
            continue
        require_file(path)
        if name.endswith(".index.json"):
            weight_map = json.loads(path.read_text()).get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                raise ValueError(f"Invalid model weight index: {path}")
            for shard in weight_map.values():
                if not isinstance(shard, str) or Path(shard).is_absolute() or ".." in Path(shard).parts:
                    raise ValueError(f"Invalid model shard path in {path}")
            for shard in set(weight_map.values()):
                require_file(model_dir / shard)
        return
    raise ValueError(f"Missing model weights: {model_dir}")


def link_asset(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink() and target.resolve() == source.resolve():
        return
    if target.exists() or target.is_symlink():
        raise ValueError(f"Refusing to overwrite existing asset: {target}")
    target.symlink_to(source.resolve(), target_is_directory=source.is_dir())


def cache_local_repo(source, repo_id, cache):
    # A local-only cache key, not a claimed upstream commit or content checksum.
    revision = hashlib.sha1(str(source.resolve()).encode(), usedforsecurity=False).hexdigest()
    repo_cache = cache / ("models--" + repo_id.replace("/", "--"))
    link_asset(source, repo_cache / "snapshots" / revision)
    ref = repo_cache / "refs/main"
    ref.parent.mkdir(parents=True, exist_ok=True)
    if ref.exists() and ref.read_text().strip() != revision:
        raise ValueError(f"Refusing to replace existing Hugging Face cache ref: {ref}")
    ref.write_text(revision)


def job_environment(root, job):
    env = dict(os.environ)
    env.update(job.get("env", {}))
    env.pop("UV_RUN", None)
    env.update(
        {
            "VERL_USE_UV": "0",
            "ENGINE": os.environ["SAIL_IMAGE_BACKEND"],
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_HUB_ENABLE_HF_TRANSFER": "0",
            "PYTHONUNBUFFERED": "1",
            "HF_HUB_CACHE": str(Path(env["HOME"]) / ".cache/huggingface/hub"),
            "PYTHONPATH": str(root) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""),
        }
    )
    return env


def dataset_asset(nas, relative):
    # Accept both models/hf_data and sibling hf_data layouts of the NAS store.
    for base in (nas / "hf_data", nas.parent / "hf_data"):
        path = base / relative
        if path.exists():
            return path
    raise ValueError(f"Missing NAS dataset asset: {relative}")


def provision_assets(root, workflow, job_id, job, env):
    if not env.get("NAS_MODELS_ROOT"):
        raise ValueError("PPU_NAS_MODELS_ROOT secret is required")
    nas = Path(env["NAS_MODELS_ROOT"])
    if (nas / "models").is_dir():
        nas = nas / "models"
    home = Path(env["HOME"])
    models = home / "models"
    # Keep the root writable: model_engine creates ~/models/test_model locally.
    if models.is_symlink():
        raise ValueError("Refusing to write through an existing ~/models symlink")
    models.mkdir(parents=True, exist_ok=True)
    cache = Path(env.get("HF_HUB_CACHE", str(home / ".cache/huggingface/hub")))
    for rel in JOB_MODELS[workflow][job_id]:
        check_model(nas / rel)
        link_asset(nas / rel, models / rel)
        cache_local_repo(nas / rel, rel, cache)
        print(f"[assets] model preflight passed: {rel}", flush=True)
    commands = "\n".join(step.get("run", "") for step in job["steps"])
    for script, output in PREPROCESS_OUTPUTS.items():
        if f"examples/data_preprocess/{script}.py" not in commands:
            continue
        rel = {
            "gsm8k": "gsm8k",
            "gsm8k_multiturn_sft": "gsm8k",
            "geo3k": "hiyouga/geometry3k",
            "pokemon": "pokemon-gpt4o-captions",
        }[script]
        source = dataset_asset(nas, rel)
        if not source.is_dir() or not any(p.is_file() and p.stat().st_size > 0 for p in source.rglob("*")):
            raise ValueError(f"Missing or empty dataset: {source}")
        link_asset(source, models / "hf_data" / rel)
        (home / "data" / output).mkdir(parents=True, exist_ok=True)
    if workflow == "sgl.yml" and job_id == "sgl":
        rel = "openai/gpt-oss-20b"
        check_model(nas / rel, weights=False)
        require_file(nas / rel / "tokenizer.json")
        link_asset(nas / rel, models / rel)
        cache_local_repo(nas / rel, rel, cache)
        video = "hf_data/test-videos/space_woaudio.mp4"
        source = dataset_asset(nas, "test-videos/space_woaudio.mp4")
        require_file(source)
        link_asset(source, models / video)


def adapt_command(command):
    command = command.replace("$UV_RUN ", "").replace("${UV_RUN} ", "")
    command = command.replace("uv pip list", "python3 -m pip list")
    command = re.sub(r"(?<![\w/])(?<!-m )pytest(?=\s)", "python3 -m pytest", command)
    command = command.replace("nvidia-smi", "ppu-smi")
    if "--with transformers==4.54.1 " in command:
        command = command.replace("--with transformers==4.54.1 ", "")
        command = (
            'overlay=$(mktemp -d "${RUNNER_TEMP}/transformers-4.54.1-XXXXXX")\n'
            'python3 -m pip install --no-deps --target "$overlay" '
            "transformers==4.54.1 tokenizers==0.21.4 huggingface-hub==0.36.2\n"
            'export PYTHONPATH="$overlay${PYTHONPATH:+:${PYTHONPATH}}"\n' + command
        )
    if "$UV_RUN" in command or "${UV_RUN}" in command or "--with " in command:
        raise ValueError("Unsupported uv execution syntax; update the Sail infrastructure adapter")
    lines = []
    for line in command.splitlines():
        match = re.search(r"python3 examples/data_preprocess/(\w+)\.py", line)
        if match:
            script = match.group(1)
            output = PREPROCESS_OUTPUTS[script]
            # Use an absolute writable output, including pokemon.py which does not expand '~'.
            line = re.sub(r"\s+--local_(?:save_dir|dir)\s+\S+", "", line)
            line += f' --local_save_dir "${{HOME}}/data/{output}"'
            lines.append(f'mkdir -p "${{HOME}}/data/{output}"')
            lines.append(line)
            for split in ("train", "test"):
                lines.append(f'test -s "${{HOME}}/data/{output}/{split}.parquet"')
        elif re.search(r"\bhf download ", line):
            match = re.search(r"hf download (\S+) --local-dir (\S+)", line)
            if not match:
                raise ValueError("Unsupported model download syntax")
            lines.append(f'test -s "{match.group(2)}/config.json"')
        else:
            lines.append(line)
    return "\n".join(lines) + "\n"


def planned_steps(job):
    steps = []
    for step in job["steps"]:
        if "uses" in step:
            if step["uses"].startswith("actions/checkout@"):
                continue
            raise ValueError(f"Unsupported upstream action: {step['uses']}")
        if "if" in step or "continue-on-error" in step:
            raise ValueError("New upstream step condition requires explicit Sail adaptation")
        command = step["run"]
        if "UV_CACHE_DIR" in command and "GITHUB_ENV" in command:
            continue
        if "pip3 install" in command:
            expected = [
                "pip3 install -r requirements-test.txt",
                "pip3 install --no-deps -e .",
                "pip3 install veomni==0.1.11 --ignore-requires-python --no-deps --index-url https://pypi.org/simple/",
                "pip3 install transformers==5.5.3",
            ]
            if command.splitlines() != expected:
                raise ValueError("New upstream install step requires explicit Sail adaptation")
            # The Sail image already includes veomni and its compatible transformers.
            command = "python3 -c \"import importlib.metadata as m; assert m.version('veomni') == '0.1.11'\"\n"
        steps.append((step.get("name", "Upstream test step"), adapt_command(command)))
    return steps


def execute_steps(root, steps, env):
    runner_temp = Path(env.get("RUNNER_TEMP", "/tmp/sail-workflow"))
    runner_temp.mkdir(parents=True, exist_ok=True)
    env = dict(env, RUNNER_TEMP=str(runner_temp))
    for index, (name, command) in enumerate(steps, 1):
        print(f"::group::[{index}/{len(steps)}] {name}", flush=True)
        # Every upstream step has a fresh shell; successful explicit 'exit' must not
        # skip later test groups. Files/checkpoints remain in the same worker pod.
        try:
            subprocess.run(
                ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", command], cwd=root, env=env, check=True
            )
        finally:
            print("::endgroup::", flush=True)
    print(f"[sail] completed all {len(steps)} upstream run steps", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workflow", required=True)
    parser.add_argument("--job", required=True)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    job = load_job(root, args.workflow, args.job)
    backend = "sglang" if args.workflow in ("sgl.yml", "reward_model_sglang.yml") else "vllm"
    if os.environ.get("SAIL_IMAGE_BACKEND") != backend:
        raise ValueError(f"This job requires the Sail {backend} image")
    steps = planned_steps(job)
    env = job_environment(root, job)
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != int(env.get("NPROC_PER_NODE", "8")):
        raise ValueError("PPU device allocation does not match the requested card count")
    for package in ("pytest", "pytest-asyncio", "pytest-rerunfailures"):
        importlib.metadata.version(package)
    provision_assets(root, args.workflow, args.job, job, env)
    if shutil.which("ppu-smi"):
        subprocess.run(["ppu-smi"], env=env, check=False)
    else:
        print("[warn] ppu-smi unavailable")
    if not args.prepare_only:
        execute_steps(root, steps, env)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, importlib.metadata.PackageNotFoundError, subprocess.CalledProcessError) as exc:
        print(f"::error::{exc}", file=sys.stderr, flush=True)
        sys.exit(exc.returncode if isinstance(exc, subprocess.CalledProcessError) else 1)
