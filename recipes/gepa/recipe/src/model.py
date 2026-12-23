"""The calls to the model that reflects: the model that the scenario serves, or one outside Reef."""

import http.client
import json
import os
import signal
import time
import urllib.error
import urllib.request
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager

from reef_client.provider_protocol import provider_headers
from reef_client.recipe import Reef

#: The seconds before each repeat of a call that found no model.
RETRY_WAITS = (2.0, 10.0)
#: The statuses with which a model refuses the request itself, such as a context that is too long. Another attempt
#: gets the same answer.
REFUSED = (400, 413, 422)
#: The statuses that say that the model is busy, starts or failed. A later attempt may pass.
UNAVAILABLE = (408, 409, 425, 429, 500, 502, 503, 504, 529)
#: The most tokens of one reply of the Messages API, which needs a limit.
ANTHROPIC_MAX_TOKENS = 8192


class SettingsError(Exception):
    """The recipe's config, or the deployment, cannot run the method until a person corrects it."""


class ModelRefusedError(Exception):
    """The model refused the request itself (``REFUSED``)."""


class ModelUnavailableError(Exception):
    """No model answered: the address does not answer or breaks its reply off, or it gave one of ``UNAVAILABLE``."""


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """Follows no redirect. The default handler sends the key on to the address that the redirect names."""

    def redirect_request(self, *_: object) -> None:
        return None


#: Opens the model's address, and no other one.
OPENER = urllib.request.build_opener(NoRedirect)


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


class Model:
    """One model endpoint.

    Values: ``url`` is its address without ``/v1``. ``name`` is the model of each request; ``active`` is the model
    that the scenario serves. ``key`` is the API key, or None. ``api`` is ``openai`` or ``anthropic``.
    ``timeout_s`` is the seconds that one call may take. Purpose: ``of_config`` makes it from the recipe's config, and
    each iteration calls ``chat`` once.
    """

    def __init__(self, url: str, name: str, key: str | None, api: str, timeout_s: float) -> None:
        if api not in ("openai", "anthropic"):
            raise SettingsError(f"model_api is openai or anthropic, not {api!r}")
        self.url, self.name, self.key, self.api, self.timeout_s = url.rstrip("/"), name, key, api, timeout_s

    @classmethod
    def of_config(cls, reef: Reef, config: Mapping, timeout_s: float) -> "Model":
        """The model of ``config``: the one at ``model_url`` with the key of the variable ``model_api_key_env``, or,
        without a ``model_url``, the one that the scenario serves. ``SettingsError`` when the scenario serves none, or
        when the variable is not set or one of Reef's."""
        name, api = str(config.get("model", "active")), str(config.get("model_api", "openai"))
        if config.get("model_url"):
            variable = str(config.get("model_api_key_env") or "")
            if variable.startswith("REEF_"):
                # The token of the round, which opens this run, is in such a variable.
                raise SettingsError(
                    f"model_api_key_env names {variable}: a name that starts with REEF_ is Reef's, and its value never "
                    "goes to a model outside. Give the key another name in src.secrets"
                )
            key = os.environ.get(variable) if variable else None
            if variable and not key:
                raise SettingsError(f"model_api_key_env names {variable}, which is not set: add it to src.secrets")
            return cls(str(config["model_url"]), name, key, api, timeout_s)
        if reef.model_url is None:
            raise SettingsError("the scenario serves no model: set model_url to a model that reflects")
        return cls(reef.model_url, name, reef.model_token, api, timeout_s)

    def chat(self, prompt: str) -> str:
        """The text that the model answers to ``prompt``, sent as one user message; empty when the reply holds no text.

        ``ModelRefusedError`` and ``ModelUnavailableError`` say why no reply came; a call that found no model was
        repeated after each of ``RETRY_WAITS`` first. ``urllib.error.HTTPError`` for another status, such as a wrong
        key, which only a person can correct, and ``SettingsError`` for a redirect.
        """
        for wait in (*RETRY_WAITS, None):
            try:
                return reply_text(self.post(prompt))
            except ModelUnavailableError as exc:
                # A call that ran into the time limit is not repeated at once: each one can take the whole limit.
                if wait is None or isinstance(exc.__cause__, OutOfTimeError | TimeoutError):
                    raise
                time.sleep(wait)
        raise AssertionError("the last attempt returns or raises")

    def post(self, prompt: str) -> object:
        """The JSON answer to one request; None when the answer is not JSON."""
        body: dict = {"model": self.name, "messages": [{"role": "user", "content": prompt}]}
        if self.api == "anthropic":
            path = "/v1/messages"
            body["max_tokens"] = ANTHROPIC_MAX_TOKENS
        else:
            path = "/v1/chat/completions"
        request = urllib.request.Request(
            self.url + path,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", **provider_headers(path, self.key)},
            method="POST",
        )
        try:
            with deadline(self.timeout_s), OPENER.open(request) as response:
                answer = response.read()
        except urllib.error.HTTPError as exc:
            if exc.code < 400:
                raise SettingsError(
                    f"the model answered with a redirect (HTTP {exc.code}), which a model call does not follow: set "
                    "model_url to its last address"
                ) from exc
            if exc.code in REFUSED:
                raise ModelRefusedError(f"the model refused the request with status {exc.code}") from exc
            if exc.code in UNAVAILABLE:
                raise ModelUnavailableError(f"the model answered with status {exc.code}") from exc
            raise
        except (OutOfTimeError, OSError, http.client.HTTPException) as exc:
            # An error of the connection has its cause in ``reason``.
            cause = exc.reason if isinstance(exc, urllib.error.URLError) else exc
            raise ModelUnavailableError(f"no model answered: {cause}") from (
                cause if isinstance(cause, BaseException) else exc
            )
        try:
            return json.loads(answer)
        except ValueError:
            return None


def reply_text(answer: object) -> str:
    """The text of the model's ``answer``, of either API; empty for an answer without text."""
    if not isinstance(answer, Mapping):
        return ""
    choices = answer.get("choices")
    if isinstance(choices, Sequence) and choices and isinstance(choices[0], Mapping):
        message = choices[0].get("message")
        content = message.get("content") if isinstance(message, Mapping) else None
        return content if isinstance(content, str) else ""
    blocks = answer.get("content")
    if not isinstance(blocks, list):
        return ""
    return "".join(
        str(block.get("text", "")) for block in blocks if isinstance(block, Mapping) and block.get("type") == "text"
    )
