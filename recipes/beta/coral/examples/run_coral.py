"""Run a CORAL task through Reef, in place of ``coral start``: with the adapter in CORAL's gateway, and the watcher that
reports each graded attempt.

Copy it into the directory of the task, beside ``task.yaml`` and ``litellm_config.yaml``, and run it there. See
``recipes/beta/coral/README.md``.
"""

import os
import threading
from pathlib import Path

from coral.agent.manager import AgentManager
from coral.config import CoralConfig

from recipes.beta.coral.examples.adapter.gateway_launcher import attach_reef_adapter_to_agent_manager
from recipes.beta.coral.examples.adapter.watcher import AttemptWatcher

REEF_URL = "http://127.0.0.1:8900"
SCENARIO = "coral-demo"
RUN_ID = "coral-1"  # a new one for each run
TASK = Path(__file__).resolve().parent  # holds task.yaml and litellm_config.yaml
WORK = Path("work/coral").resolve()


def main() -> None:
    token = os.environ["REEF_TOKEN"]  # before any agent starts: without it the watcher cannot report
    os.environ["REEF_API_BASE"] = f"{REEF_URL}/v1"  # litellm_config.yaml reads it, and REEF_TOKEN
    config = CoralConfig.from_yaml(TASK / "task.yaml")
    config.task_dir = TASK
    config.workspace.repo_path = str((TASK / config.workspace.repo_path).resolve())
    config.workspace.results_dir = str(WORK / "results")
    config.run.session = "local"
    manager = AgentManager(config, verbose=True, config_dir=TASK)

    # Before start_all: the middleware goes into the gateway when the manager starts it, before any agent calls it.
    journal = attach_reef_adapter_to_agent_manager(
        manager, scenario=SCENARIO, journal_path=WORK / "calls.jsonl", extra_tags={"coral-run": RUN_ID}
    )
    stop = threading.Event()
    reporting = None
    try:
        manager.start_all()
        # After start_all: the manager then knows the directory of the run's attempts.
        watcher = AttemptWatcher(
            coral_dir=manager.paths.coral_dir,
            journal=journal,
            reef_url=REEF_URL,
            scenario=SCENARIO,
            run_id=RUN_ID,
            token=token,
            state_path=WORK / "reported.json",
        )
        thread = threading.Thread(target=watcher.run, args=(stop,), daemon=True)
        thread.start()
        reporting = thread
        manager.monitor_loop()  # until the run stops, by its attempt budget or with Ctrl+C
    finally:
        manager.stop_all()
        stop.set()
        # Also after Ctrl+C or an error, for the attempts that are graded but not reported.
        if reporting is not None:
            reporting.join(timeout=60)  # the watcher reports once more after the stop
            if reporting.is_alive():
                print("The reports did not finish in time: Reef may not have the last attempts")
            else:
                watcher.poll_once()  # what an error in the thread left unreported


# CORAL starts its grader as a process, which can import this file again.
if __name__ == "__main__":
    main()
