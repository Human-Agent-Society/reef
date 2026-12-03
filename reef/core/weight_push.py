"""The NCCL weight push: a training job sends the weights of its last checkpoint to the serving engines.

A training job whose workers still hold the weights of its last checkpoint offers them while it waits for that
checkpoint's activation: it runs a ``WeightOffer`` as a named Ray actor in ``WEIGHT_OFFER_NAMESPACE``. An inference
component that loads a directory of full weights looks for an offer whose export holds the same files, and asks it
to push the weights to its engines over NCCL. Without such an offer, or when the push fails, the engines read the
directory. Training implements the offer and inference calls it, so the contract sits below both.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

#: The Ray namespace of the weight offers: every named actor in it is a ``WeightOffer``.
WEIGHT_OFFER_NAMESPACE = "reef-weight-offers"


class WeightOffer(ABC):
    """A training job's offer of the weights that its workers hold.

    Values: ``export_directory`` is the absolute path of the Hugging Face export whose weights the workers hold,
    unchanged since they saved it, or the empty string while they hold no saved weights; once set, it stays for
    the life of the offer. Purpose: the driver of a training job runs one as a named Ray actor in
    ``WEIGHT_OFFER_NAMESPACE``; the SGLang worker of an inference component calls it to load a checkpoint of that
    job.
    """

    @abstractmethod
    def export_directory(self) -> str:
        """The absolute path of the export whose weights the workers hold, or the empty string."""

    @abstractmethod
    def push(self, engines: Sequence[object], engine_gpu_counts: Sequence[int], runtime_load_id: str) -> None:
        """Send the weights of ``export_directory`` to ``engines`` over NCCL, and return when every engine has them.

        ``engines`` are the Ray handles of paused SGLang engines, and ``engine_gpu_counts`` the GPUs of each. Each
        engine then reports ``runtime_load_id``. The call raises when the push failed or the offer has ended; the
        engines may then hold a part of the new weights, and must load them again.
        """
