"""The Designer, which each round calls through Reef."""

import http.client
import json
import os
import signal
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator, Mapping
from contextlib import contextmanager

from reef_client.recipe import Reef

#: The statuses with which a model refuses the request itself. Another attempt gets the same answer.
REFUSED = (400, 413, 422)
#: The statuses that say that the model is busy, starts or failed. A later attempt may pass.
UNAVAILABLE = (408, 409, 425, 429, 500, 502, 503, 504, 529)
#: The most bytes of an answer that the script reads. An answer also holds the reasoning before the reply.
MAX_ANSWER_BYTES = 16 * 1024 * 1024
#: The most characters of the message of an error answer that the script repeats.
ERROR_CHARACTERS = 300


class ModelRefusedError(Exception):
    """The model refused the request itself (``REFUSED``)."""


class ModelUnavailableError(Exception):
    """No model answered: the address does not answer, or it gave one of ``UNAVAILABLE``."""


class OversizeReplyError(Exception):
    """The model's answer has more than ``MAX_ANSWER_BYTES``."""


class OutOfTimeError(Exception):
    """A call took its whole time (``deadline``). It is no ``OSError``: ``socket.create_connection`` catches those, and
    goes on with the next address of the host."""


@contextmanager
def deadline(seconds: float) -> Iterator[None]:
    """Raises ``OutOfTimeError`` in its block once that took ``seconds``. A socket's own timeout starts again with each
    piece of a reply, so it never ends a call whose reply trickles. Only the main thread can use it."""

    def _out_of_time(*_: object) -> None:
        raise OutOfTimeError(f"no whole reply in {seconds:g} seconds")

    signal.signal(signal.SIGALRM, _out_of_time)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def model_url(reef: Reef, name: str) -> str:
    """The base URL of the calls to the model ``name``, without ``/v1``. ``SystemExit`` when the round has none."""
    if name == "active":
        if reef.model_url is None:
            raise SystemExit(
                "the scenario serves no model: set model to a name of inference.models in the deployment file"
            )
        return reef.model_url
    models_url = os.environ.get("REEF_MODELS_URL")
    if not models_url:
        raise SystemExit(
            f"{name!r} names a model of inference.models in the deployment file, but this round has no REEF_MODELS_URL: "
            "run the recipe on a Reef that has this setting"
        )
    return f"{models_url.rstrip('/')}/{urllib.parse.quote(name, safe='')}"


def error_text(status: int, answer: bytes) -> str:
    """What the error ``answer`` says: its status, and the message of its JSON body, or the whole text of another body.
    A 404 also says where to look: Reef or the provider does not know the model."""
    try:
        message = json.loads(answer)["error"]["message"]
    except (ValueError, LookupError, TypeError):
        message = answer.decode("utf-8", "replace")
    text = f"HTTP {status}: {' '.join(str(message).split())[:ERROR_CHARACTERS]}"
    if status == 404:
        text += ". Check the entry of the model in inference.models of the deployment file"
    return text


class Model:
    """The Designer, which the round calls through Reef.

    Values: ``name`` is ``active``, the model that the scenario serves, or a name of ``inference.models`` in the
    deployment file. ``url`` is the base URL of its calls (``model_url``), and ``token`` the token of the round.
    ``options`` holds more fields of each request, and ``timeout_s`` is the seconds that one call may take. Purpose: the
    script makes it from the recipe's config, and each proposal calls ``chat``.
    """

    def __init__(self, reef: Reef, name: str, options: Mapping, timeout_s: float) -> None:
        if not isinstance(options, Mapping):
            raise SystemExit("model_options is an object")
        self.name, self.url, self.token = name, model_url(reef, name), reef.token
        self.options, self.timeout_s = dict(options), timeout_s

    def chat(self, system: str, prompt: str) -> str:
        """The text that the model answers to ``prompt`` under ``system``; empty when the reply holds no text.

        ``ModelRefusedError`` and ``ModelUnavailableError`` say why no reply came. ``OversizeReplyError`` for an answer
        that is too long to read. ``SystemExit`` for another refusal, such as of the name of the model, which only a
        person can correct."""
        messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        request = urllib.request.Request(
            f"{self.url}/v1/chat/completions",
            data=json.dumps({**self.options, "model": self.name, "messages": messages}).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.token}"},
        )
        try:
            with deadline(self.timeout_s):
                try:
                    with urllib.request.urlopen(request) as response:
                        status, answer = response.status, response.read(MAX_ANSWER_BYTES + 1)
                except urllib.error.HTTPError as exc:
                    status, answer = exc.code, exc.read()
        except (OutOfTimeError, OSError, http.client.HTTPException) as exc:
            raise ModelUnavailableError(f"no model answered: {exc}") from exc
        if status in REFUSED:
            raise ModelRefusedError(f"the model {self.name} refused the request with {error_text(status, answer)}")
        if status in UNAVAILABLE:
            raise ModelUnavailableError(f"the model {self.name} answered {error_text(status, answer)}")
        if status >= 300:
            raise SystemExit(f"the model {self.name} answered {error_text(status, answer)}")
        if len(answer) > MAX_ANSWER_BYTES:
            raise OversizeReplyError(f"the answer has more than {MAX_ANSWER_BYTES} bytes")
        try:
            text = json.loads(answer)["choices"][0]["message"]["content"]
        except (ValueError, LookupError, TypeError, RecursionError):
            return ""
        return text if isinstance(text, str) else ""
