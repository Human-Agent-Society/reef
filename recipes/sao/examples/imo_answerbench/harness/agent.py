"""Harbor agent that drives several scored rollouts of one IMO problem through Reef.

The problem arrives as the trial's ``instruction``. The agent looks up its gold
answer and runs ``ROLLOUTS`` rollouts through Reef's ``/v1/chat/completions``,
scoring each \\boxed{} answer against the gold with the strict equivalence rule
the Harbor verifier uses and reporting the binary reward (1.0 correct, 0.0 wrong)
against that rollout's receipt. A rollout whose reply ended normally is one training step; the
metadata of the trial gives their number, for which ``run.py`` waits. The last
completion is written to ``/workspace/answer.txt`` for the Harbor verifier, and a
watcher thread posts the verifier's own reward to Reef once Harbor ends the trial.
"""

import asyncio
import atexit
import json
import os
import shlex
import threading
import time

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from reef_client import ReefClient

from .finish import reply_trains
from .report import post_report

#: The Reef that ``run.sh`` starts from ``serve.yaml``. Its token is ``REEF_TOKEN``, which ``run.sh`` makes.
SERVICE_URL = "http://127.0.0.1:8900"
#: The scenario on which ``run.sh`` runs the recipe, and the recipe's name.
SCENARIO = "sao-smoke"
RECIPE = "sao"
#: Scored rollouts per task, and the generation window each one gets.
ROLLOUTS = 6
MAX_TOKENS = 2048
#: Where the agent writes the last completion for the Harbor verifier.
ANSWER_PATH = "/workspace/answer.txt"

#: Gold answers, keyed by a prefix that identifies one of the three IMO
#: problems, exactly as they appear in the IMOAnswerBench dump.
GOLD_ANSWERS = {
    "Let $u \\ge 2$": r"$2^{u-2}$",
    "Let $x_0, x_1": r"$-\frac{2023}{2024^2}$",
    "For a real number $T$": r"$\frac{1}{2}$",
}


from .grader import answers_equal, extract_answer


class HarborAgent(BaseAgent):
    """One Harbor trial — one IMO problem — as ``ROLLOUTS`` scored rollouts."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._client = ReefClient(SERVICE_URL, token=os.environ["REEF_TOKEN"], timeout_s=1800)  # long IMO generations
        # Harbor runs the verifier after run() returns and ends the trial by
        # writing result.json; watch for it from construction, so the verifier
        # reward still reaches Reef when the rollouts themselves failed.
        self._report_watch_from = time.time()
        self._reporter = threading.Thread(target=self._report_trial_result, daemon=True)
        self._reporter.start()
        atexit.register(self._reporter.join, 10.0)  # don't drop an in-flight report

    @staticmethod
    def name() -> str:
        return "reef-sao"

    def version(self) -> str | None:
        return None

    async def setup(self, environment: BaseEnvironment) -> None:
        """Create the scenario if it does not exist yet: the inference routes serve only a scenario that exists."""
        await asyncio.to_thread(self._client.post, "/reef/scenarios", SCENARIO, {"name": SCENARIO})

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        gold = next(answer for prefix, answer in GOLD_ANSWERS.items() if instruction.startswith(prefix))

        agent_record_ids = []
        trained_rollouts = 0
        for index in range(ROLLOUTS):
            response, agent_record_id = await asyncio.to_thread(self._ask_reef, instruction)
            completion = response["choices"][0]["message"]["content"]
            predicted = extract_answer(completion)
            score = 1.0 if answers_equal(gold, predicted) else 0.0
            self._client.report(SCENARIO, {"score": score, "references": [agent_record_id]})
            agent_record_ids.append(agent_record_id)
            trains = reply_trains(response)
            trained_rollouts += trains
            left_out = "" if trains else " (its reply did not end normally: it does not train)"
            print(f"[{RECIPE} {index}] score={score:.1f} predicted={predicted!r}{left_out}", flush=True)

        # The last completion is the one the Harbor verifier scores.
        result = await environment.exec(f"printf %s {shlex.quote(completion)} > {ANSWER_PATH}")
        if result.return_code != 0:
            raise RuntimeError(f"writing {ANSWER_PATH} failed: {result.stderr}")

        reef = {"agent_record_ids": agent_record_ids, "trained_rollouts": trained_rollouts}
        context.metadata = {**(context.metadata or {}), "reef": reef}
        context.n_input_tokens = response["usage"]["prompt_tokens"]
        context.n_output_tokens = response["usage"]["completion_tokens"]

    def _ask_reef(self, instruction: str) -> tuple[dict, str]:
        return self._client.inference_with_record(
            SCENARIO,
            "/v1/chat/completions",
            {
                "model": self.model_name,
                "messages": [{"role": "user", "content": instruction}],
                "max_tokens": MAX_TOKENS,
                "temperature": 1.0,
                "top_p": 1.0,
            },
        )

    def _report_trial_result(self) -> None:
        """Post the verifier reward once Harbor writes result.json in the trial directory."""
        result_path = self.logs_dir.parent / "result.json"
        while not (result_path.exists() and result_path.stat().st_mtime >= self._report_watch_from):
            time.sleep(1.0)
        result = json.loads(result_path.read_text(encoding="utf-8"))
        post_report(result, client=self._client, scenario=SCENARIO)
        self.logger.info("reported verifier reward %s to reef", result["verifier_result"]["rewards"]["reward"])
