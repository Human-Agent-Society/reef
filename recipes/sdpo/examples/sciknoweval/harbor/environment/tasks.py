"""The five tasks of Table 3 of SDPO: their splits, their prompts and their scorers.

Everything here is the pinned reference's (lasgroup/SDPO at ``7c457fc1b1f6``),
which the task image clones:

- ``datasets/sciknoweval/<domain>/`` and ``datasets/tooluse/`` each hold a
  ``train.json`` and a ``test.json`` of JSON lines. The splits are the
  authors'.
- ``data/preprocess.py`` builds the request: the row's ``system`` text as the
  system message when the row has one, then its ``prompt`` as the user
  message. Every SciKnowEval row has the same system prompt; the tool-use rows
  have none.
- ``verl/utils/reward_score/feedback/__init__.py`` selects the scorer by the
  row's ``dataset``: ``mcq.py`` for ``sciknoweval`` and ``tooluse.py`` for
  ``tooluse``. Each gives 1.0 or 0.0.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

#: The task that this container trains, one of ``TASK_DIRECTORIES``; ``split_directory`` checks it.
TASK = os.environ.get("SDPO_TASK", "chemistry")
#: The reference checkout that the task image clones at its pin.
REFERENCE_DIR = Path("/opt/sdpo-reference")
#: Each task's directory of ``train.json`` and ``test.json`` in the reference checkout. In Biology, 181 training
#: and 19 test questions have two options, but their system prompt still says four: the prompt is the authors'.
TASK_DIRECTORIES = {
    "chemistry": "datasets/sciknoweval/chemistry",
    "physics": "datasets/sciknoweval/physics",
    "biology": "datasets/sciknoweval/biology",
    "material": "datasets/sciknoweval/material",
    "tooluse": "datasets/tooluse",
}
#: The values of a row's ``dataset``: each names the reference's scorer for the row.
DATASETS = ("sciknoweval", "tooluse")
#: ``tooluse.py``'s patterns: an action name, and the JSON object of an action's input.
ACTION_PATTERN = re.compile(r"Action:\s*(\w+)")
ACTION_INPUT_PATTERN = re.compile(r"Action Input:\s*({.*?})", re.DOTALL)


@dataclass(frozen=True)
class Question:
    """One row of a reference split, as the request and the scorer read it.

    Values: a row belongs to the type if and only if its ``dataset`` is one
    of ``DATASETS`` and its ``answer`` fits that dataset. ``dataset`` selects
    the scorer. ``answer`` is the target. For ``sciknoweval`` it is any
    string: the option letter, which the scorer compares with the response's
    answer text. For ``tooluse`` it is the JSON text of a list of calls. Each
    call is an object with a string ``Action``, the tool's name, and a string
    ``Action_Input``, the JSON text of an object. ``system`` is the system
    message, or ``None`` when the row has none. ``prompt`` is the user
    message. The constructor checks ``dataset`` and ``answer``.
    Purpose: ``load_split`` makes the values. The stage reads them to sample
    a question (``messages``) and to score a response (``score``).
    """

    dataset: str
    system: str | None
    prompt: str
    answer: str

    def __post_init__(self) -> None:
        if self.dataset not in DATASETS:
            raise ValueError(f"no scorer for dataset {self.dataset!r}; the reference scores {DATASETS}")
        if self.dataset == "tooluse":
            try:
                calls = json.loads(self.answer)
                is_call_list = isinstance(calls, list) and all(
                    isinstance(call, dict)
                    and isinstance(call.get("Action"), str)
                    and isinstance(call.get("Action_Input"), str)
                    and isinstance(json.loads(call["Action_Input"]), dict)
                    for call in calls
                )
            except json.JSONDecodeError:
                is_call_list = False
            if not is_call_list:
                raise ValueError(
                    "a tooluse answer is the JSON text of a list of calls, each with a string Action and an "
                    f"Action_Input that is the JSON text of an object: {self.answer[:200]!r}"
                )

    def messages(self) -> list[dict[str, str]]:
        """The reference's request: the system message when the row has one, then the prompt."""
        return (
            [{"role": "user", "content": self.prompt}]
            if self.system is None
            else [{"role": "system", "content": self.system}, {"role": "user", "content": self.prompt}]
        )

    def score(self, response: str) -> float:
        """The reference's reward of ``response``: 1.0 or 0.0, by the scorer that ``dataset`` selects.

        For ``sciknoweval`` the scorer is ``mcq.compute_score``: 1.0 when the
        answer text (``mcq_answer``) equals the option letter. For ``tooluse``
        it is ``tooluse_score``.
        """
        return (
            float(mcq_answer(response) == self.answer)
            if self.dataset == "sciknoweval"
            else tooluse_score(response, self.answer)
        )


def split_directory(task: str) -> Path:
    """The directory of ``task``'s ``train.json`` and ``test.json`` in the reference checkout."""
    if task not in TASK_DIRECTORIES:
        raise ValueError(f"unknown task {task!r}; choose one of {', '.join(TASK_DIRECTORIES)}")
    return REFERENCE_DIR / TASK_DIRECTORIES[task]


def load_split(directory: Path, split: str) -> list[Question]:
    """The ``train`` or ``test`` split in ``directory`` as questions, in file order."""
    path = directory / f"{split}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; the image clones the reference at its pin")
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [Question(row["dataset"], row["system"], row["prompt"], row["answer"]) for row in rows]


def mcq_answer(response: str) -> str:
    """The text that ``mcq.extract_xml_answer`` reads: after the last ``<answer>``, up to the next ``</answer>``.

    The text is stripped. A response without ``<answer>`` gives its own text
    up to its first ``</answer>``.
    """
    return response.split("<answer>")[-1].split("</answer>")[0].strip()


def tooluse_score(response: str, answer: str) -> float:
    """``tooluse.compute_score``: 1.0 when the response makes the target's calls, else 0.0.

    ``answer`` is a JSON list of ``{"Action": name, "Action_Input": JSON
    object text}``. Two conditions give 1.0:

    - The multiset of the response's action names, the word after each
      ``Action:``, equals the multiset of the target's names.
    - The response's inputs, the JSON objects after each ``Action Input:``
      that parse, merged in order with ``dict.update``, equal the target's
      inputs merged the same way. So the calls are compared only through the
      last value of each key.

    The reference's patterns stay as they are, so that this scorer gives the
    paper's numbers. ``{.*?}`` ends an input at its first ``}``. So an input
    with a nested object never parses, and a ``}`` in a string parses only as
    ``\\u007d``. ``\\w+`` ends a name at its first other character, such as
    ``-``. A target whose merged inputs hold a nested object, or whose name
    holds such a character, never scores 1.0. Written as the dataset writes
    them, 204 of the 4046 training targets and 2 of the 68 test targets score
    0.0.
    """
    calls = json.loads(answer)
    target_inputs: dict[str, object] = {}
    for call in calls:
        target_inputs.update(json.loads(call["Action_Input"]))
    response_inputs: dict[str, object] = {}
    for block in ACTION_INPUT_PATTERN.findall(response):
        try:
            response_inputs.update(json.loads(block))
        except json.JSONDecodeError:
            continue  # the reference skips an input that does not parse
    names_match = Counter(ACTION_PATTERN.findall(response)) == Counter(call["Action"] for call in calls)
    return 1.0 if names_match and response_inputs == target_inputs else 0.0
