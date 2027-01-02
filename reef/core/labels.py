"""The labels that a caller gives an evaluation or a recipe run: a small map of strings that Reef keeps and answers, and
does not read itself."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping

#: The most labels of one object.
MAX_LABELS = 16
#: The name of a label. It has no ``:``, ``=`` or ``/``.
LABEL_NAME = re.compile(r"[a-z0-9][a-z0-9_.-]{0,63}")
#: The most characters of the value of a label.
MAX_LABEL_CHARACTERS = 256


def check_labels(labels: object) -> dict[str, str]:
    """Return ``labels`` as a dict if a caller can give them to an object; else raise ``ValueError``.

    They are a mapping of at most ``MAX_LABELS`` entries. Each name is a string that ``LABEL_NAME`` matches in full.
    Each value is a string of 1 to ``MAX_LABEL_CHARACTERS`` characters that is not only whitespace and has no control
    character, line or paragraph separator, or surrogate (Unicode categories Cc, Zl, Zp and Cs). The check changes no
    name and no value.

    Purpose: control checks the labels of a request with it before it stores them. A read of a stored evaluation or
    recipe run does not, so a later Reef can raise these limits while an older one still reads them. A read of a
    scenario's ``artifact_evaluation`` settings does, as it checks their other fields.
    """
    if not isinstance(labels, Mapping):
        raise ValueError("labels must be an object of strings")
    if len(labels) > MAX_LABELS:
        raise ValueError(f"there are at most {MAX_LABELS} labels")
    for name, value in labels.items():
        if not isinstance(name, str) or LABEL_NAME.fullmatch(name) is None:
            raise ValueError(
                f"the label name {name!r:.80} is not 1 to 64 lowercase letters, digits, '_', '.' or '-', "
                "with a letter or a digit first"
            )
        if (
            not isinstance(value, str)
            or not value.strip()
            or len(value) > MAX_LABEL_CHARACTERS
            or any(unicodedata.category(character) in ("Cc", "Cs", "Zl", "Zp") for character in value)
        ):
            raise ValueError(
                f"the label {name!r} needs one line of 1 to {MAX_LABEL_CHARACTERS} characters, not all "
                "spaces and without a control character such as a tab"
            )
    return dict(labels)
