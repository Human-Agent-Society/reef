"""The proposer: a model outside Reef, which each round calls through Reef."""

import http.client
import json
import os
import signal
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager

#: The seconds before each repeat of a call that found no model.
RETRY_WAITS = (2.0, 10.0)
#: The statuses with which a model refuses the prompt itself, such as one that is too long.
REFUSED = (400, 413, 422)
#: The statuses that pass with time, beside each of 500 and more: a model that starts, is busy or aborted the call.
PASSING = (408, 409, 425, 429)
#: The most characters of the message of an error answer that the script repeats.
ERROR_CHARACTERS = 300


class SettingsError(Exception):
    """The recipe's config, or the deployment, cannot run the search until a person corrects it."""


class NoReplyError(Exception):
    """The proposer answered without a text."""


class ModelUnavailableError(Exception):
    """The proposer does not answer now: a later call may succeed."""


class OutOfTimeError(Exception):
    """The time of a call is over. It is no ``OSError``: ``socket.create_connection`` catches those, and would go on with
    the next address of the host, without a deadline."""


@contextmanager
def deadline(seconds: float) -> Iterator[None]:
    """Raises ``OutOfTimeError`` in its block once that took ``seconds``. A socket's own timeout starts again with each
    address of the host and each piece of a reply, so it never ends a call whose reply trickles. Only the main thread
    can use it."""

    def _out_of_time(*_: object) -> None:
        raise OutOfTimeError

    before = signal.signal(signal.SIGALRM, _out_of_time)
    signal.setitimer(signal.ITIMER_REAL, max(seconds, 0.001))
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, before)


def model_url(name: str) -> str:
    """The base URL of the calls to the model ``name``, without ``/v1``. ``SettingsError`` when ``name`` names no
    proposer, or when the round has no such URL."""
    if name in ("", "active"):
        raise SettingsError(
            "set model to a proposer, by its name in inference.models of the deployment file: the harness under test must "
            "not propose its own improvements"
        )
    models_url = os.environ.get("REEF_MODELS_URL")
    if not models_url:
        raise SettingsError(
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
    """The proposer, which the round calls through Reef.

    Values: ``name`` is a name of ``inference.models`` in the deployment file, ``url`` the base URL of its calls
    (``model_url``), ``token`` the token of the round, and ``timeout_s`` the seconds that one ``chat`` may take. Purpose:
    the settings of a round make it, and each iteration calls ``chat`` once.
    """

    def __init__(self, token: str, name: str, timeout_s: float) -> None:
        self.name, self.url, self.token, self.timeout_s = name, model_url(name), token, timeout_s

    def chat(self, system: str, prompt: str) -> str:
        """The text of the reply to ``prompt`` below the ``system`` prompt, in at most ``timeout_s`` seconds.

        A call that found no model repeats after each of ``RETRY_WAITS``, within the same time. ``NoReplyError`` for an
        answer without text, ``ModelUnavailableError`` when no answer came, and ``SettingsError`` for an answer that
        only a person can correct: a refusal of the prompt, of the name of the model or of the key.
        """
        ends = time.monotonic() + self.timeout_s
        for wait in (*RETRY_WAITS, None):
            try:
                with deadline(ends - time.monotonic()):
                    answer = self.post(system, prompt)
            except OutOfTimeError as exc:
                raise ModelUnavailableError(
                    f"the model {self.name} gave no whole reply in {self.timeout_s:g} seconds"
                ) from exc
            except ModelUnavailableError:
                if wait is None or time.monotonic() + wait >= ends:
                    raise
                time.sleep(wait)
            else:
                return reply_text(answer)
        raise AssertionError("the last attempt returns or raises")

    def post(self, system: str, prompt: str) -> bytes:
        """The body of the answer to one request."""
        messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        request = urllib.request.Request(
            f"{self.url}/v1/chat/completions",
            data=json.dumps({"model": self.name, "messages": messages}).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.token}"},
        )
        try:
            try:
                with urllib.request.urlopen(request) as response:
                    status, answer = response.status, response.read()
            except urllib.error.HTTPError as exc:
                status, answer = exc.code, exc.read()
        except (OSError, http.client.HTTPException) as exc:
            raise ModelUnavailableError(f"the model {self.name} is not reachable: {exc}") from exc
        if status in REFUSED:
            raise SettingsError(
                f"the model {self.name} refused the prompt with {error_text(status, answer)}. When the prompt is too "
                "long, lower max_runs or run_chars, or name a model with a longer context"
            )
        if status in PASSING or status >= 500:
            raise ModelUnavailableError(f"the model {self.name} answered {error_text(status, answer)}")
        if status >= 300:
            raise SettingsError(f"the model {self.name} answered {error_text(status, answer)}")
        return answer


def reply_text(answer: bytes) -> str:
    """The assistant's text in the body ``answer``; ``NoReplyError`` for an answer without one."""
    try:
        text = json.loads(answer)["choices"][0]["message"]["content"]
    except (ValueError, LookupError, TypeError, RecursionError):
        text = None
    if not isinstance(text, str) or not text:
        raise NoReplyError("the reply holds no text")
    return text
