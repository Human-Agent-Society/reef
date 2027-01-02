"""One Harbor task job on real Slime workers: run.py NAME async|sync [restart-after-checkpoints]."""

import json
import sys
import time
from pathlib import Path

sys.path[:0] = ["/root/exp", "/workspace/Reef"]
from tasks import make_tasks
from tests.support.job_data import job_data_ref

from reef.protocol.samples import TaskSample
from reef.protocol.training.job_data import JobData
from reef.storage.data.training_job import TrainingJob
from reef.train.slime_backend.component import SlimeTrainingComponent
from reef.train.slime_backend.objectives.native import TASK_ASYNC_ROLLOUT_PATH
from reef.train.slime_backend.settings import SlimeSettings

MODEL = "/root/models/m"
TASKS, BATCH = 12, 2
name, mode = sys.argv[1:3]
restart_after = int(sys.argv[3]) if len(sys.argv) > 3 else 0
extra = json.loads(Path("/root/exp/extra.json").read_text()) if Path("/root/exp/extra.json").exists() else []
root = Path("/root/runs") / name
began = time.time()


def say(text: str) -> None:
    print(f"{time.time() - began:7.1f}s {text}", flush=True)


ARGUMENTS = (
    "--megatron-to-hf-mode=bridge",
    f"--load={root}/megatron",
    f"--save={root}/megatron",
    f"--save-hf={root}/hf/{{rollout_id}}",
    "--save-interval=1",
    "--micro-batch-size=1",
    "--actor-num-nodes=1",
    "--actor-num-gpus-per-node=1",
    "--num-gpus-per-node=2",
    "--rollout-num-gpus=1",
    "--rollout-num-gpus-per-engine=1",
    "--tensor-model-parallel-size=1",
    "--pipeline-model-parallel-size=1",
    "--seq-length=16384",
    "--sglang-context-length=16384",
    "--sglang-mem-fraction-static=0.7",
    "--use-dynamic-batch-size",
    "--max-tokens-per-gpu=7168",
    *([f"--rollout-function-path={TASK_ASYNC_ROLLOUT_PATH}"] if mode == "async" else []),
    "--attention-backend=flash",
    "--custom-megatron-init-path=te_sdpa.install",
    *extra,
)
SETTINGS = SlimeSettings(
    arguments=ARGUMENTS,
    execution={"execution": {"training": "ray", "rollout": "ray"}},
    ray_address="127.0.0.1:6379",
    namespace=f"exp-{name}",
)
PARAMETERS = {
    "objective": "slime_dataset",
    "save_interval": 1,
    "harbor": {
        "concurrency": 16,
        "agent": {
            "import_path": "overlap_agent:OverlapAgent",
            "model_name": "openai/{model}",
            "kwargs": {"base_url": "{base_url}"},
        },
    },
    "options": {
        "advantage-estimator": "grpo",
        "num-rollout": 1000,
        "rollout-batch-size": BATCH,
        "n-samples-per-prompt": 2,
        "global-batch-size": 2 * BATCH,
        "rollout-max-response-len": 1500,
        "optimizer": "adam",
        "lr": 1e-6,
        "lr-decay-style": "constant",
    },
}


def main() -> None:
    component = SlimeTrainingComponent(SETTINGS)
    component.start_jobs()
    paths = make_tasks(root / "tasks", TASKS, 1)
    data = JobData("tasks", tuple(TaskSample(path, metadata={"task": {"name": path.name}}) for path in paths))
    start = str(component.model_base_start(MODEL))
    component.submit(TrainingJob("job", "slime", start, job_data_ref(data), PARAMETERS, scenario="exp"))
    say("submitted")
    seen, restarts = 0, 0
    while True:
        status = component.status("job")
        if len(status.checkpoints) > seen:
            seen = len(status.checkpoints)
            metrics = status.checkpoints[-1].metrics
            shown = {key: value for key, value in metrics.items() if "weights_age" in key or "raw_reward" in key}
            say(f"checkpoint {seen} at step {status.checkpoints[-1].step}: {shown}")
        if restart_after and not restarts and seen >= restart_after:
            restarts = 1
            say("closing the component")
            component.close()
            say("closed; starting a new component")
            component = SlimeTrainingComponent(SETTINGS)
            component.start_jobs()
        if status.state not in ("queued", "running"):
            break
        time.sleep(0.2)
    say(f"{status.state} {status.error or ''} {json.dumps(dict(status.metrics or {}), default=str)}")
    directory = component.job_directory("job")
    rows = directory / "trained-groups.jsonl"
    if rows.exists():
        print(rows.read_text())
        trained = {}
        for row in map(json.loads, rows.read_text().splitlines()):
            trained[row["step"], row["prompt_id"]] = row
        say(f"distinct trained prompts: {len({key[1] for key in trained})} of {TASKS}; rows {len(trained)}")
    component.close()
    say("released")


main()
