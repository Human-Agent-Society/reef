"""The calls to the Designer: the model that the scenario serves, or one outside Reef."""

import http.client
import json
import os
import signal
import urllib.error
import urllib.request
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from reef_client.provider_protocol import provider_headers
from reef_client.recipe import Reef

#: The statuses with which a model refuses the request itself. Another attempt gets the same answer.
REFUSED = (400, 413, 422)
#: The statuses that say that the model is busy, starts or failed. A later attempt may pass.
UNAVAILABLE = (408, 409, 425, 429, 500, 502, 503, 504, 529)
#: The most bytes of an answer that the script reads. An answer also holds the reasoning before the reply.
MAX_ANSWER_BYTES = 16 * 1024 * 1024
PATHS = {"openai": "/v1/chat/completions", "responses": "/v1/responses"}


class ModelRefusedError(Exception):
    """The model refused the request itself (``REFUSED``)."""


class ModelUnavailableError(Exception):
    """No model answered: the address does not answer, or it gave one of ``UNAVAILABLE``."""


class OversizeReplyError(Exception):
    """The model's answer has more than ``MAX_ANSWER_BYTES``."""


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """Follows no redirect, so that the key goes to the model's host alone."""

    def redirect_request(self, *_: Any) -> None:
        return None


class OutOfTimeError(Exception):
    """A call took its whole time (``deadline``). It is no ``OSError``: ``socket.create_connection`` catches those, and
    goes on with the next address of the host."""


@contextmanager
def deadline(seconds: float) -> Iterator[None]:
    """Raises ``OutOfTimeError`` in its block once that took ``seconds``. A socket's own timeout starts again with each
    piece of a reply, so it never ends a call whose reply trickles. Only the main thread can use it."""

    def _out_of_time(*_: Any) -> None:
        raise OutOfTimeError(f"no whole reply in {seconds:g} seconds")

    signal.signal(signal.SIGALRM, _out_of_time)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


class Model:
    """One model endpoint.

    Values: ``url`` is its address without ``/v1``. ``name`` is the model of each request; ``active`` is the model
    that the scenario serves. ``key`` is the API key, or None. ``api`` is one of ``PATHS``. ``options`` holds more fields
    of each request, and ``timeout`` is the seconds that one call may take. Purpose: ``of_config`` makes it from the
    recipe's config, and each proposal calls ``chat``.
    """

    def __init__(self, url: str, name: str, key: str | None, api: str, options: Mapping, timeout: float) -> None:
        self.url, self.name, self.key, self.api = url.rstrip("/"), name, key, api
        self.options, self.timeout = dict(options), timeout
        self.opener = urllib.request.build_opener(NoRedirect)

    @classmethod
    def of_config(cls, reef: Reef, config: Mapping) -> "Model":
        """The Designer of ``config``: the model at ``model_url`` with the key of the variable ``model_api_key_env``, or,
        without a ``model_url``, the one that the scenario serves. ``SystemExit`` with the reason for a config that
        names none."""
        name, api, options = str(config["model"]), str(config["model_api"]), config["model_options"]
        timeout = float(config["model_timeout_seconds"])
        if api not in PATHS or not isinstance(options, Mapping) or timeout <= 0:
            raise SystemExit(
                f"model_api is one of {', '.join(PATHS)}, model_options an object and model_timeout_seconds above 0"
            )
        if not config["model_url"]:
            if reef.model_url is None:
                raise SystemExit("the scenario serves no model: set model_url to a model that writes the tasks")
            return cls(reef.model_url, name, reef.model_token, api, options, timeout)
        if not str(config["model_url"]).startswith(("http://", "https://")):
            raise SystemExit("model_url is an http or https URL without /v1")
        variable = str(config["model_api_key_env"] or "")
        if variable.startswith("REEF_"):
            # The token of the round, which opens this run, is in such a variable.
            raise SystemExit(
                f"model_api_key_env names {variable}: a name that starts with REEF_ is Reef's, and its value never goes "
                "to a model outside. Give the key another name in src.secrets"
            )
        key = os.environ.get(variable) if variable else None
        if variable and not key:
            raise SystemExit(f"model_api_key_env names {variable}, which is not set: add it to src.secrets")
        return cls(str(config["model_url"]), name, key, api, options, timeout)

    def chat(self, system: str, prompt: str) -> str:
        """The text that the model answers to ``prompt`` under ``system``; empty when the reply holds no text.

        ``ModelRefusedError`` and ``ModelUnavailableError`` say why no reply came, with the status alone: a provider's
        error text can repeat the prompt or the key. ``OversizeReplyError`` for an answer that is too long to read.
        ``urllib.error.HTTPError`` for another status, such as a wrong key or a redirect, which only a person can
        correct."""
        return reply_text(self.post(system, prompt))

    def post(self, system: str, prompt: str) -> object:
        """The JSON answer to one request; None when the answer is not JSON."""
        if self.api == "responses":
            text = [{"type": "input_text", "text": prompt}]
            asked: dict[str, Any] = {"input": [{"role": "user", "content": text}], "instructions": system}
        else:
            asked = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]}
        path = PATHS[self.api]
        request = urllib.request.Request(
            self.url + path,
            data=json.dumps({**self.options, "model": self.name, **asked}).encode(),
            headers={"Content-Type": "application/json", **provider_headers(path, self.key)},
            method="POST",
        )
        try:
            with deadline(self.timeout), self.opener.open(request) as response:
                answer = response.read(MAX_ANSWER_BYTES + 1)
        except urllib.error.HTTPError as exc:
            if exc.code in REFUSED:
                raise ModelRefusedError(f"the model refused the request with status {exc.code}") from exc
            if exc.code in UNAVAILABLE:
                raise ModelUnavailableError(f"the model answered with status {exc.code}") from exc
            raise
        except (OutOfTimeError, OSError, http.client.HTTPException) as exc:
            raise ModelUnavailableError(f"no model answered: {exc!r}") from exc
        if len(answer) > MAX_ANSWER_BYTES:
            raise OversizeReplyError(f"the answer has more than {MAX_ANSWER_BYTES} bytes")
        try:
            return json.loads(answer)
        except (ValueError, RecursionError):
            return None


def reply_text(answer: Any) -> str:
    """The text of the model's ``answer``, of either API; empty for an answer in another shape."""
    try:
        if "output" in answer:
            return "".join(
                part["text"]
                for item in answer["output"]
                if item["type"] == "message"
                for part in item["content"]
                if part["type"] == "output_text"
            )
        text = answer["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return ""
    return text if isinstance(text, str) else ""
