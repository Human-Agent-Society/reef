"""The proposer: one model endpoint outside Reef."""

import http.client
import json
import os
import signal
import time
import urllib.error
import urllib.request
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from reef_client.provider_protocol import provider_headers

#: The route of each API that the proposer can speak.
ROUTES = {"openai": "/v1/chat/completions", "responses": "/v1/responses", "anthropic": "/v1/messages"}
#: The most tokens of one reply of the Messages API, which needs a limit. A reply holds a whole tree.
ANTHROPIC_MAX_TOKENS = 32_000
#: The seconds before each repeat of a call that found no model.
RETRY_WAITS = (2.0, 10.0)
#: The statuses with which a model refuses the prompt itself, such as one that is too long.
REFUSED = (400, 413, 422)
#: The statuses that a person must correct: the key, the address or the name of the model is wrong.
MISCONFIGURED = (401, 403, 404)


class SettingsError(Exception):
    """The recipe's config, or the deployment, cannot run the search until a person corrects it."""


class NoReplyError(Exception):
    """The proposer answered without a text."""


class ModelUnavailableError(Exception):
    """The proposer does not answer now: a later call may succeed."""


class OutOfTimeError(Exception):
    """The time of a call is over. It is no ``OSError``: ``socket.create_connection`` catches those, and would go on with
    the next address of the host, without a deadline."""


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """Follows no redirect. The default handler sends the key on to the address that the redirect names."""

    def redirect_request(self, *_: Any) -> None:
        return None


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


class Model:
    """The endpoint of the proposer.

    Values: ``url`` is its address without ``/v1``, ``name`` the model to ask for, ``key`` its key or None, ``api`` a
    key of ``ROUTES``, and ``timeout_s`` the seconds that one ``chat`` may take. Purpose: the settings of a round make
    it, and each iteration calls ``chat`` once.
    """

    def __init__(self, url: str, name: str, key: str | None, api: str, timeout_s: float) -> None:
        if not url or not name:
            raise SettingsError(
                "set model_url and model to a proposer outside Reef: the harness under test must not propose its own "
                "improvements"
            )
        if not url.lower().startswith(("https://", "http://")):
            raise SettingsError(f"model_url is an address that starts with https:// or http://, not {url!r}")
        if api not in ROUTES:
            raise SettingsError(f"model_api is one of {', '.join(ROUTES)}, not {api!r}")
        self.url, self.name, self.key, self.api, self.timeout_s = url.rstrip("/"), name, key, api, timeout_s
        self.opener = urllib.request.build_opener(NoRedirect)

    @classmethod
    def of_config(cls, config: Mapping[str, Any], timeout_s: float) -> "Model":
        """The proposer that ``config`` names. ``SettingsError`` when it names none, a key that is not set, or a variable
        that Reef sets, such as the token of the round, which opens this run."""
        variable = str(config.get("model_api_key_env") or "")
        if variable.startswith("REEF_"):
            raise SettingsError(
                f"model_api_key_env names {variable}: a name that starts with REEF_ is Reef's, and its value never goes "
                "to the proposer. Give the key another name in src.secrets"
            )
        if variable and not os.environ.get(variable):
            raise SettingsError(f"model_api_key_env names {variable}, which is not set: add it to src.secrets")
        return cls(
            str(config.get("model_url") or ""),
            str(config.get("model") or ""),
            os.environ[variable] if variable else None,
            str(config.get("model_api") or "openai"),
            timeout_s,
        )

    def chat(self, system: str, prompt: str) -> str:
        """The text of the reply to ``prompt`` below the ``system`` prompt, in at most ``timeout_s`` seconds.

        A call that found no model repeats after each of ``RETRY_WAITS``, within the same time. ``NoReplyError`` for an
        answer without text, ``ModelUnavailableError`` when no answer came, and ``SettingsError`` for an answer that
        only a person can correct: a refusal of the prompt or of the key, or a redirect.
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
                return self.reply_text(answer)
        raise AssertionError("the last attempt returns or raises")

    def post(self, system: str, prompt: str) -> bytes:
        """The body of the answer to one request."""
        messages = [{"role": "user", "content": prompt}]
        body: dict[str, Any] = {"model": self.name}
        if self.api == "anthropic":
            body.update(max_tokens=ANTHROPIC_MAX_TOKENS, system=system, messages=messages)
        else:
            field = "input" if self.api == "responses" else "messages"
            body[field] = [{"role": "system", "content": system}, *messages]
        route = ROUTES[self.api]
        request = urllib.request.Request(
            self.url + route,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", **provider_headers(route, self.key)},
            method="POST",
        )
        try:
            with self.opener.open(request) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            if exc.code < 400:
                raise SettingsError(
                    f"the model {self.name} answered with a redirect (HTTP {exc.code}), which a model call does not "
                    "follow: set model_url to its last address"
                ) from exc
            if exc.code in REFUSED:
                raise SettingsError(
                    f"the model {self.name} refused the prompt with HTTP {exc.code}. When the prompt is too long, lower "
                    "max_runs or run_chars, or name a model with a longer context"
                ) from exc
            if exc.code in MISCONFIGURED:
                raise SettingsError(
                    f"the model {self.name} answered HTTP {exc.code}: correct its address, name or key"
                ) from exc
            raise ModelUnavailableError(f"the model {self.name} answered HTTP {exc.code}") from exc
        except (OSError, http.client.HTTPException) as exc:
            raise ModelUnavailableError(f"the model {self.name} is not reachable: {exc}") from exc

    def reply_text(self, body: bytes) -> str:
        """The assistant's text in the answer ``body``; ``NoReplyError`` for an answer without one."""
        try:
            answer = json.loads(body)
            if self.api == "openai":
                text = answer["choices"][0]["message"]["content"]
            elif self.api == "anthropic":
                text = "".join(block["text"] for block in answer["content"] if block.get("type") == "text")
            else:
                text = "".join(
                    part["text"]
                    for item in answer["output"]
                    if item.get("type") == "message" and item.get("role") == "assistant"
                    for part in item["content"]
                    if part.get("type") == "output_text"
                )
        except (ValueError, LookupError, TypeError, AttributeError, RecursionError) as exc:
            raise NoReplyError("the reply holds no text") from exc
        if not isinstance(text, str) or not text:
            raise NoReplyError("the reply holds no text")
        return text
