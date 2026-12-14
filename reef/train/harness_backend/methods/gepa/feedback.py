"""What the reflection model reads about one run of a minibatch: the example, and the feedback text about it.

Each value here is computed from one run alone: its task, its answer and its score. In the standard form of a
recipe that is the concern of the samples service. GEPA keeps it in the training service, for two reasons:

- A minibatch is the parent's runs. The samples service makes samples only of the runs that clients report, which
  are runs of the served tree. When the parent is another candidate of the archive, ``GEPA.minibatch`` starts its
  runs in the job (``Services.evaluate``), and no samples stage reads them.
- The ``Feedback`` is a setting of the method (``evolution.method.config.feedback``), and a driver may bind it to
  data that only its process holds, as the AIME example does. A samples stage builds its plugins from its own
  config, in the process of the samples service.

So ``GEPA.run`` calls ``reflective_dataset`` for every parent, in one place.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

from reef.core.plugins import ConfiguredPlugin

#: GEPA's reflective dataset keys. The names are load bearing: the copied
#: prompt tells the reflection model to read them.
INPUTS_KEY = "Inputs"
OUTPUTS_KEY = "Generated Outputs"
FEEDBACK_KEY = "Feedback"


class Feedback(ConfiguredPlugin, ABC):
    """What the reflection model reads about one minibatch example.

    Purpose: a deployment names a subclass in the ``feedback`` setting of
    ``GEPA``; ``ScoreFeedback`` is the default. ``feedback`` returns the
    sentence that the example's reflective record shows.
    """

    @abstractmethod
    def feedback(self, task: str, output: str, score: float) -> str:
        """The sentence about ``output``, the answer to ``task`` that scored ``score``."""


class ScoreFeedback(Feedback):
    """GEPA's default feedback: the score restated as text.

    It is weak on purpose. A benchmark that can say why an answer was wrong
    should say so through its own ``Feedback``, because that sentence is the
    whole signal that reflection gets.
    Purpose: ``GEPA`` uses it when its settings name no ``feedback``.
    """

    def feedback(self, task: str, output: str, score: float) -> str:
        return f"This response scored {score:.3f}. A better response would score higher."


@dataclass(frozen=True)
class Example:
    """One minibatch example as reflection sees it: input, output, grade.

    Values: ``task`` is the prompt, ``output`` the final answer the parent's
    run gave, and ``score`` its grade, 0.0 for a run that gave none.
    ``error`` says why the run failed, empty when it did not; it replaces
    the feedback, because the failure is the only feedback there is.
    Purpose: ``GEPA.minibatch`` makes one per minibatch task, and
    ``reflective_dataset`` renders them into the reflective dataset.
    """

    task: str
    output: str
    score: float
    error: str = ""


def reflective_dataset(minibatch: Sequence[Example], feedback: Feedback) -> list[dict[str, str]]:
    """GEPA's reflective dataset: one record per minibatch example, whose feedback text ``feedback`` writes."""
    return [
        {
            INPUTS_KEY: example.task,
            OUTPUTS_KEY: example.output,
            FEEDBACK_KEY: example.error or feedback.feedback(example.task, example.output, example.score),
        }
        for example in minibatch
    ]


__all__ = ["Example", "Feedback", "ScoreFeedback", "reflective_dataset"]
