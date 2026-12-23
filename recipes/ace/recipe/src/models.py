"""The model of the Reflector and the Curator: the scenario's served model, or one outside Reef."""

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

#: The route of each API that a model can speak.
ROUTES = {"openai": "/v1/chat/completions", "responses": "/v1/responses", "anthropic": "/v1/messages"}
#: An Anthropic request must name its longest reply, in tokens.
ANTHROPIC_MAX_TOKENS = 4096
#: The statuses of a request that the model refuses for what it holds, so a repeat would fail too.
REFUSED = (400, 413, 422)
#: The statuses that pass with time, beside each of 500 and more: a model that starts, is busy or aborted the call.
PASSING = (408, 409, 425, 429)


class NoReplyError(Exception):
    """The model gave no text for a request: it refused the request, or answered without a text."""


class ModelUnavailableError(Exception):
    """The model does not answer now: the same call may succeed later."""


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """Follows no redirect. The default handler sends the key on to the address that the redirect names."""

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

    Values: ``url`` is its base URL without ``/v1``, ``model`` the name to ask for, ``api_key`` its key or None,
    ``api`` a key of ``ROUTES``, and ``timeout_s`` the seconds that one call may take. Purpose: ``model_of`` makes it
    from the recipe's config, and ``algorithm`` asks it.
    """

    def __init__(self, url: str, model: str, api_key: str | None, api: str = "openai", timeout_s: float = 600.0):
        if api not in ROUTES:
            raise SystemExit(f"model_api is one of {', '.join(ROUTES)}, not {api!r}")
        if not timeout_s > 0:
            raise SystemExit("model_timeout_s is above 0")
        self.url = url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.api = api
        self.timeout_s = timeout_s
        self.opener = urllib.request.build_opener(NoRedirect)

    def ask(self, system: str, prompt: str) -> str:
        """The text of the model's reply to ``prompt`` with the instructions ``system``. ``NoReplyError`` when it
        gives none, ``ModelUnavailableError`` when it does not answer now; ``SystemExit`` for a redirect, which says
        that ``url`` is wrong, and ``urllib.error.HTTPError`` for another refusal, such as of the key."""
        asked = {"role": "user", "content": prompt}
        messages = [{"role": "system", "content": system}, asked]
        body: dict[str, Any] = {"model": self.model}
        if self.api == "anthropic":
            body |= {"max_tokens": ANTHROPIC_MAX_TOKENS, "system": system, "messages": [asked]}
        elif self.api == "responses":
            body["input"] = messages
        else:
            body["messages"] = messages
        route = ROUTES[self.api]
        request = urllib.request.Request(
            self.url + route,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", **provider_headers(route, self.api_key)},
            method="POST",
        )
        try:
            with deadline(self.timeout_s), self.opener.open(request) as response:
                answer = response.read()
        except urllib.error.HTTPError as exc:
            if exc.code in REFUSED:
                raise NoReplyError(f"the model {self.model} refused the request with HTTP {exc.code}") from exc
            if exc.code < 400:
                raise SystemExit(
                    f"the model {self.model} answered with a redirect (HTTP {exc.code}), which a model call does not "
                    "follow: set model_url to its last address"
                ) from exc
            if exc.code in PASSING or exc.code >= 500:
                raise ModelUnavailableError(f"the model {self.model} answered HTTP {exc.code}") from exc
            raise
        except (OutOfTimeError, OSError, http.client.HTTPException) as exc:
            raise ModelUnavailableError(f"the model {self.model} is not reachable: {exc}") from exc
        try:
            return self.reply_text(json.loads(answer))
        except (ValueError, LookupError, TypeError, AttributeError) as exc:
            raise NoReplyError(f"the model {self.model} returned no text") from exc

    def reply_text(self, answer: Any) -> str:
        """The assistant text of the response object ``answer``; ``ValueError``, or another error of a wrong shape,
        without one."""
        if self.api == "openai":
            text = answer["choices"][0]["message"]["content"]
        elif self.api == "anthropic":
            text = "".join(block["text"] for block in answer["content"] if block.get("type") == "text")
        else:
            pieces = [
                part["text"]
                for item in answer["output"]
                if item.get("type") == "message" and item.get("role") == "assistant"
                for part in item["content"]
                if part.get("type") == "output_text"
            ]
            text = "".join(pieces) if pieces else None
        if not isinstance(text, str):
            raise ValueError("the reply holds no text")
        return text


def model_of(reef: Reef, config: Mapping[str, Any]) -> Model:
    """The model of ``config``: the one named ``model`` at ``model_url``, with the key of the variable
    ``model_api_key_env``, or, without a ``model_url``, ``active``, the one that the scenario serves. ``SystemExit``
    names what is missing."""
    url, name = str(config.get("model_url") or ""), str(config.get("model") or "active")
    api, timeout_s = str(config.get("model_api", "openai")), float(config.get("model_timeout_s", 600))
    if not url:
        if name != "active":
            raise SystemExit(
                f"model is active without a model_url: set model_url to the address of the model {name!r}"
            )
        if reef.model_url is None:
            raise SystemExit("the scenario serves no model: set model_url and model to a model outside Reef")
        return Model(reef.model_url, name, reef.model_token, api, timeout_s)
    if name == "active":
        raise SystemExit(f"active is the model that the scenario serves: set model to the name of the model at {url}")
    key_name = str(config.get("model_api_key_env") or "")
    # The token of the round, which opens this run, is in such a variable.
    if key_name.startswith("REEF_"):
        raise SystemExit(
            f"model_api_key_env names {key_name}: a name that starts with REEF_ is Reef's, and its value never goes to a "
            "model outside. Give the key another name in src.secrets"
        )
    if key_name and not os.environ.get(key_name):
        raise SystemExit(f"model_api_key_env names {key_name}, which is not set: list it in src.secrets of recipe.yml")
    return Model(url, name, os.environ[key_name] if key_name else None, api, timeout_s)
