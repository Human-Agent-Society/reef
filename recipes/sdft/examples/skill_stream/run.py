"""Figure 3 of arXiv:2601.19897 through reef-eval: one model learns Tool Use, then Science Q&A, by SDFT.

The stream is two Harbor tasks, ``harbor/tooluse`` then ``harbor/science``,
run under ``harness:HarborAgent``. Each stage is a fresh Reef stack started
from the previous stage's exported weights, the way the reference
implementation chains its single-task runs. The stage's scenario runs the SDFT
recipe directory (``recipes/sdft/recipe``) with ``config.json``, and the
learning-rate schedule of its jobs spans exactly the stage's steps. The stack
takes eight GPUs (four for the actor, four for the rollout engines) and one
host port, and the stream names it, so a second stream on other GPUs and
another port (``CUDA_VISIBLE_DEVICES``, ``REEF_PORT``) runs beside it: a smoke
beside the full run.

For each stage:

    start   — ``docker compose up`` with the stage's state directory, then
              ``reef recipe run`` on the stage's scenario, with the stage's
              starting weights as its model and its step count in the config,
              and a client token of that scenario for the task's containers
    run     — ``lab.run`` builds the task's images, starts the judge, and
              runs the stage in the task container; the judge scores the
              served model on both skills every few steps
    record  — the verifier's final reward (this task's accuracy after the
              last step, the other skill's beside it) and every judge score
              land in the Lab store tagged ``stream``, ``arm``, ``position``
    stop    — ``docker compose down``; the stage's HF export seeds the next

Rows already recorded are skipped, so a crashed stream resumes; a new
``--stream`` name starts over.

    uv run --no-project --python 3.12 --with "reef-eval[harbor]" --with reef-client \\
        --with-editable . run.py
    SDFT_STEPS=2 ... run.py --stream smoke      # two steps per stage
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from reef_eval import Lab

HERE = Path(__file__).resolve().parent
HARBOR = HERE / "harbor"
STAGES = ("tooluse", "science")
#: The reference's training splits: the stage's step count follows from them.
TRAINING_PROMPTS = {"tooluse": 4046, "science": 2674}
#: The rows' ``arm`` tag in the Lab store.
ARM = "sdft"
#: The stack's GPUs (eight comma-separated ids) and the host port its Reef publishes.
DEFAULT_GPUS = "0,1,2,3,4,5,6,7"
DEFAULT_PORT = 28902
#: The usual address of a Linux host on Docker's bridge. A round's container has no name for the host there.
DOCKER_BRIDGE = "172.17.0.1"
AGENT = {"name": "harness:HarborAgent", "model_name": "reef"}
#: The stack's container name prefix, as docker-compose.yaml fixes it; the stream's name follows.
CONTAINER = "reef-sdft-skills"
#: Container paths: the base model under the models mount, and the recipe directory that each stage's scenario runs.
BASE_MODEL = "/root/models/Qwen2.5-7B-Instruct"
RECIPE = "/workspace/Reef/recipes/sdft/recipe"
#: The port Reef listens on inside the stack's container (serve.yaml's reef.port).
CONTAINER_PORT = 28902

#: The experiment's state, which the stack's container mounts at the same path.
RUN_DIR = Path(os.environ.get("RUN_DIR", HERE / "work")).resolve()


def stage_config() -> dict[str, Any]:
    """``config.json``, the config of the recipe's run on every stage."""
    return json.loads((HERE / "config.json").read_text())


def stage_steps(task: str) -> int:
    """Optimizer steps the stage runs: the runner's schedule over the split, capped like the runner."""
    epochs = int(os.environ.get("SDFT_EPOCHS", "2"))
    cap = int(os.environ.get("SDFT_STEPS", "0"))
    steps = epochs * TRAINING_PROMPTS[task] // stage_config()["job_samples"]
    return min(steps, cap) if cap else steps


def run_config(steps: int) -> dict[str, Any]:
    """The config of the recipe's run on a stage of ``steps`` steps: ``config.json``, with the cosine schedule over the
    stage's steps.

    A smoke run's few steps still get a schedule longer than the warmup, as Megatron insists; its learning rate then
    never leaves the warmup ramp.
    """
    config = stage_config()
    options = config["job_parameters"]["options"]
    options["lr-decay-iters"] = max(steps, options["lr-warmup-iters"] + 1)
    return config


def latest_export(stage_dir: Path) -> Path:
    """The stage's last HF export. Slime names them by rollout ID, one per training step, in the save root of the
    stage's one scenario, below ``reef-scenarios/``."""
    exports = [path for path in stage_dir.glob("checkpoints/reef-scenarios/*/hf/*") if path.name.isdigit()]
    if not exports:
        raise FileNotFoundError(f"no HF export under {stage_dir}/checkpoints; the stage did not train")
    return max(exports, key=lambda path: int(path.name))


def stack_environment(stream: str) -> dict[str, str]:
    """What the stack and the tasks read from the environment: the stack's name, its GPUs, its host port and the
    address at which a round's container reaches that port."""
    gpus = os.environ.get("CUDA_VISIBLE_DEVICES", DEFAULT_GPUS).split(",")
    if len(gpus) != 8:
        raise ValueError(f"CUDA_VISIBLE_DEVICES must name eight GPUs, got {gpus}")
    port = os.environ.get("REEF_PORT", str(DEFAULT_PORT))
    bridge = os.environ.get("DOCKER_BRIDGE", DOCKER_BRIDGE)
    return {
        "STACK": stream,
        "REEF_HOST_PORT": port,
        "DOCKER_BRIDGE": bridge,
        "SDFT_RECIPE_API_URL": f"http://{bridge}:{port}",
        **{f"REEF_GPU_{index}": gpu.strip() for index, gpu in enumerate(gpus)},
    }


def compose(stream: str, stage_dir: Path, *arguments: str) -> None:
    """Run ``docker compose`` on the stream's stack, whose state is in ``stage_dir``."""
    subprocess.run(
        ["docker", "compose", "-p", f"skills-{stream}", "-f", str(HERE / "docker-compose.yaml"), *arguments],
        check=True,
        env={
            **os.environ,
            **stack_environment(stream),
            "RUN_DIR": str(RUN_DIR),
            "SDFT_STAGE_DIR": str(stage_dir),
        },
    )


def start_stack(stream: str, stage_dir: Path) -> None:
    """Start the stream's Reef stack; its state goes to ``stage_dir``."""
    stage_dir.mkdir(parents=True, exist_ok=True)
    print(f"==> the {stream} stack, state in {stage_dir}", flush=True)
    compose(stream, stage_dir, "up", "-d", "--build", "--wait")


def recipe_command(stream: str, command: str, scenario: str, *arguments: str) -> list[str]:
    """``reef recipe <command>`` on ``scenario``, in the container of the stream's stack."""
    url = f"http://127.0.0.1:{CONTAINER_PORT}"
    return ["docker", "exec", f"{CONTAINER}-{stream}", "reef", "recipe", command, scenario, *arguments, "--url", url]


def run_recipe(stream: str, scenario: str, model_path: str, steps: int) -> None:
    """Run the SDFT recipe directory on ``scenario``, which Reef creates with the stage's model ``model_path``, before
    its first call. A run of an earlier start of the stage goes on."""
    # Reef refuses the command while it has no such scenario.
    listed = subprocess.run(recipe_command(stream, "status", scenario), check=False, capture_output=True, text=True)
    if listed.returncode == 0 and any(run["state"] == "running" for run in json.loads(listed.stdout)["runs"]):
        print(f"==> the recipe runs on {scenario} already", flush=True)
        return
    print(f"==> the recipe on {scenario}: {model_path}, {steps} steps", flush=True)
    config = json.dumps(run_config(steps))
    arguments = (RECIPE, "--model", model_path, "--config", config)
    subprocess.run(recipe_command(stream, "run", scenario, *arguments), check=True)


def client_token(stream: str, scenario: str) -> str:
    """A client token of ``scenario``, signed in the stream's stack. The task containers get it in place of the service
    token: it opens only the calls, reports and reads of this scenario. A stage runs for two days at most."""
    command = ["docker", "exec", f"{CONTAINER}-{stream}", "reef", "token", "create", scenario, "--expires-in", "7d"]
    return subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True).stdout.strip()


def stop_stack(stream: str, stage_dir: Path) -> None:
    compose(stream, stage_dir, "down", "--timeout", "120")
    # A stack mid-step can outlive compose's grace; the next stage needs its GPUs.
    subprocess.run(["docker", "rm", "-f", f"{CONTAINER}-{stream}"], check=False, capture_output=True)


async def run_stream(stream: str, seed: int) -> None:
    lab = Lab(RUN_DIR / "lab")
    # The task containers read the host port from this process's environment.
    os.environ.update(stack_environment(stream))
    model_path = BASE_MODEL
    for position, task in enumerate(STAGES):
        stage_dir = RUN_DIR / stream / ARM / task
        tags = {"stream": stream, "arm": ARM, "position": position, "seed": seed}
        # The scenario names the stage; the task's compose file hands it to both containers, with a client token of it.
        os.environ["REEF_SCENARIO"] = f"{stream}-{ARM}-{task}"
        os.environ["SDFT_SEED"] = str(seed)
        key = f"{stream}@{position:03d}:{ARM}:{task}:seed{seed}"
        row = lab.store.get(key)
        if row is None:
            start_stack(stream, stage_dir)
            try:
                run_recipe(stream, os.environ["REEF_SCENARIO"], model_path, stage_steps(task))
                os.environ["REEF_CLIENT_TOKEN"] = client_token(stream, os.environ["REEF_SCENARIO"])
                row = await lab.run(str(HARBOR / task), AGENT, tags=tags, key=key)
            finally:
                stop_stack(stream, stage_dir)
        else:
            print(f"[{stream} {position}] {task}: recorded already, reusing its export", flush=True)
        if row.tags.get("error") or "reward" not in row.rewards:
            raise RuntimeError(
                f"stage {position} ({task}) of {stream} failed: {row.tags.get('error') or 'no reward'}; "
                f"its row is recorded under {lab.root}, so rerun with a new --stream name"
            )
        print(f"[{stream} {position}] {task}: {json.dumps(row.rewards)}", flush=True)
        model_path = str(latest_export(stage_dir))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--stream", default="skill-stream", help="the stream's name in the Lab store (a new name reruns)"
    )
    parser.add_argument("--seed", type=int, default=42, help="the training order's seed")
    arguments = parser.parse_args()
    for variable in ("REEF_TOKEN", "REEF_IMAGE", "MODEL_DIR", "REEF_ROOT"):
        if not os.environ.get(variable):
            sys.exit(f"run.py: {variable} is not set; run.sh sets it")
    asyncio.run(run_stream(arguments.stream, arguments.seed))


if __name__ == "__main__":
    main()
