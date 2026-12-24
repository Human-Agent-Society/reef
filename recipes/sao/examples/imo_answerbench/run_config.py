"""Write the config of the recipe run that ``run.sh`` starts, and print the rollouts of one job.

    python3 run_config.py config-30b.json work/new-config.json

The written file is the given one. When ``SAO_BATCH`` is set, it is the rollouts of one optimizer step in place of the
file's number: one job is one step, so it becomes ``job_samples`` and both batch sizes of Slime.
"""

import json
import os
import sys
from pathlib import Path
from typing import Any


def config_with_batch(config: dict[str, Any], batch: int) -> dict[str, Any]:
    """``config`` with ``batch`` rollouts in each job and each optimizer step. ``ValueError`` for a batch below 1."""
    if batch < 1:
        raise ValueError(f"SAO_BATCH is the rollouts of one optimizer step, at least 1, not {batch}")
    parameters = config["job_parameters"]
    sizes = {"rollout-batch-size": str(batch), "global-batch-size": str(batch)}
    return {
        **config,
        "job_samples": batch,
        "job_parameters": {**parameters, "options": {**parameters["options"], **sizes}},
    }


def main(source: str, target: str) -> None:
    config = json.loads(Path(source).read_text(encoding="utf-8"))
    batch = os.environ.get("SAO_BATCH")
    if batch:
        config = config_with_batch(config, int(batch))
    Path(target).write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(config["job_samples"])


if __name__ == "__main__":
    main(*sys.argv[1:])
