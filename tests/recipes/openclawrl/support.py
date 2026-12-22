"""The judges of the OpenClaw-RL tests: a scripted judge that the samples class asks in place of the PRM, and a stub
PRM server with a fake tokenizer, which the recipe classes and the round script both call."""

from __future__ import annotations

import collections
import importlib.util
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType

from recipes.openclawrl.samples import OpenClawRLJudgingSettings, OpenClawRLSamples
from recipes.openclawrl.turns import TurnJob, TurnJudgment


class ScriptedJudge:
    """Step 2 with scripted answers: the judgment of each turn by its receipt, given before the turn ends. A turn
    without an answer is declined. ``jobs`` lists the turns that the samples class judged, in order."""

    def __init__(self) -> None:
        self.jobs: list[TurnJob] = []
        self.answers: dict[str, TurnJudgment] = {}

    def answer(self, judgment: TurnJudgment) -> None:
        self.answers[judgment.receipt] = judgment

    async def judge(self, job: TurnJob) -> TurnJudgment:
        self.jobs.append(job)
        return self.answers.get(job.receipt, TurnJudgment(job.receipt))


def scripted_samples(judge: ScriptedJudge, settings: OpenClawRLJudgingSettings | None = None) -> OpenClawRLSamples:
    """The samples class of ``settings``, whose step 2 asks ``judge``."""
    samples = OpenClawRLSamples(settings or OpenClawRLJudgingSettings(), clients=(judge, None))
    samples.openclawrl_judging.judge = judge.judge  # type: ignore[method-assign]
    return samples


#: A ``transformers`` package with one tokenizer, for a test without the real one: ``AutoTokenizer.from_pretrained``
#: of any path gives a tokenizer whose chat template writes each message as ``<|role|>`` and its fields as JSON, then
#: ``<|end|>``, and ends a generation prompt with ``<|assistant|>``. The round script and the recipe classes both load
#: it, so the two render one turn alike.
FAKE_TRANSFORMERS = """
import json


class FakeTokenizer:
    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False, **kwargs):
        text = "" if not tools else "<|tools|>" + json.dumps(tools, sort_keys=True) + "<|end|>"
        for message in messages:
            fields = {name: value for name, value in message.items() if name != "role"}
            text += "<|" + str(message["role"]) + "|>" + json.dumps(fields, sort_keys=True) + "<|end|>"
        return text + ("<|assistant|>" if add_generation_prompt else "")


class AutoTokenizer:
    @classmethod
    def from_pretrained(cls, path, **kwargs):
        return FakeTokenizer()
"""


def fake_transformers(directory: Path) -> ModuleType:
    """Write ``FAKE_TRANSFORMERS`` as the package ``transformers`` in ``directory``, for a ``PYTHONPATH`` entry, and
    return the module, for ``sys.modules``."""
    package = directory / "transformers"
    package.mkdir(parents=True, exist_ok=True)
    (package / "__init__.py").write_text(FAKE_TRANSFORMERS)
    spec = importlib.util.spec_from_file_location("transformers", package / "__init__.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("the fake transformers package does not load")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class StubPRM:
    """A PRM's SGLang server on a port of this host, whose votes are scripted by the turn.

    The judged reply names its turn as ``reply-<turn>``. ``evaluations`` gives the evaluative judge's votes of each
    turn, one for each call in order (default 0), and ``hints`` the hint judge's: a hint text for ``\\boxed{1}``, or
    None for ``\\boxed{-1}`` (default -1). ``bodies`` holds the raw body of each request, in order of arrival.
    """

    def __init__(self, evaluations: dict[str, list[int]], hints: dict[str, list[str | None]]) -> None:
        self.evaluations = evaluations
        self.hints = hints
        self.bodies: list[bytes] = []
        self.calls: collections.Counter[tuple[str, str]] = collections.Counter()
        self.lock = threading.Lock()
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers["Content-Length"]))
                answer = json.dumps({"text": stub.answer(body)}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(answer)))
                self.end_headers()
                self.wfile.write(answer)

            def log_message(self, *args) -> None:
                pass

        class Server(ThreadingHTTPServer):
            # The round script sends 2 m votes of each of prm_concurrency turns at once.
            request_queue_size = 256

        self.server = Server(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def answer(self, body: bytes) -> str:
        text = json.loads(body)["text"]
        found = re.search(r"reply-(\w+)", text)
        turn = found.group(1) if found else ""
        kind = "hint" if "hindsight hint extraction" in text else "evaluation"
        with self.lock:
            self.bodies.append(body)
            index = self.calls[turn, kind]
            self.calls[turn, kind] += 1
        if kind == "evaluation":
            votes = self.evaluations.get(turn, [])
            return f"The next state decides. \\boxed{{{votes[index] if index < len(votes) else 0}}}"
        hints = self.hints.get(turn, [])
        hint = hints[index] if index < len(hints) else None
        return "\\boxed{-1}" if hint is None else f"\\boxed{{1}}\n[HINT_START]{hint}[HINT_END]"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
