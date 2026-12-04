"""A fake remote Tinker client and the model it serves."""

from __future__ import annotations


from tests.support.chat_templates import CharTemplate

from reef.integration.tinker.sampling import SampleResult, TinkerSampler
from reef.train.tinker_backend.checkpoints import TinkerCheckpoint
from reef.train.tinker_backend.client import TinkerClient


MODEL = "Qwen/Qwen3-8B"

#: The untrained adapter that ``RemoteClient.initialize`` saves: what a root of an older Reef holds, and what a
#: component without a seed pins in ``base/``.
UNTRAINED = TinkerCheckpoint(MODEL, 32, "tinker://base/state", "tinker://base/sampler")


class RemoteClient(TinkerClient, TinkerSampler):
    """One offline double for both SDK boundaries: the trainer's and the sampler's."""

    def __init__(self):
        self.initializations = 0
        self.calls = []
        self.learning_rates = []
        self.sampled = []
        self.kl_coefs = []
        self.closed = False
        self.fail = False
        #: The paths that resolve on no service.
        self.missing = set()
        #: The model's context window that the service states, or None for none.
        self.window = None

    def initialize(self):
        self.initializations += 1
        return UNTRAINED

    def train(self, checkpoint, batches, loss, learning_rates, *, kl_coef):
        self.calls.append((checkpoint, batches, loss))
        self.learning_rates.append(tuple(learning_rates))
        self.kl_coefs.append(kl_coef)
        if self.fail:
            raise TimeoutError("uncertain remote optimizer result")
        number = len(self.calls)
        return TinkerCheckpoint(
            checkpoint.base_model, 32, f"tinker://update-{number}/state", f"tinker://update-{number}/sampler"
        ), {"loss": -1.25}

    def render(self, messages, *, template_kwargs):
        self.rendered = (messages, template_kwargs)
        return [101, 102]

    def decode(self, tokens, *, skip_special_tokens=True):
        return "hello"

    def sample(self, sampler_path, prompt, params, *, topk_logprobs):
        self.sampled.append((sampler_path, prompt, params))
        return SampleResult((201, 202), (-0.2, -0.3), "stop")

    def chat_template(self, template_kwargs):
        return CharTemplate()

    def context_window(self):
        return self.window

    def check_remote(self, checkpoint):
        if checkpoint.state_path in self.missing:
            raise ValueError(f"the Tinker path {checkpoint.state_path} does not resolve on the configured service")

    def close(self):
        self.closed = True
