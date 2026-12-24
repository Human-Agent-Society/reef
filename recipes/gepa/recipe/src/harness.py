"""The files of a harness that GEPA rewrites: a candidate is one text for each of them."""

import re
from collections.abc import Mapping, Sequence

from model import SettingsError
from reef_client.recipe import ArtifactTree

#: The formats of the parts whose files are free text. A reflection writes prose, which breaks config and code.
TEXT_FORMATS = ("text", "skill", "command")
#: The file that ``base_rules`` gives to a harness.
RULES_FILE = "rules.md"


def check_components(tree: ArtifactTree, components: Sequence[str]) -> None:
    """``SettingsError`` unless each of ``components`` is a part of the harness whose files are free text."""
    known = [name for name, part in tree.parts.items() if part["format"] in TEXT_FORMATS]
    if not components or not set(components) <= set(known):
        raise SettingsError(
            f"components names parts of text of the {tree.adapter} harness: {', '.join(known) or 'it has none'}"
        )


def evolved_paths(files: Mapping[str, str], tree: ArtifactTree, components: Sequence[str]) -> list[str]:
    """The paths of ``files`` that are files of one of ``components``, in order."""
    patterns = [
        re.compile("[^/]+".join(re.escape(text) for text in tree.parts[name]["path"].split("{name}")))
        for name in components
    ]
    return sorted(path for path in files if any(pattern.fullmatch(path) for pattern in patterns))


def with_texts(served: Mapping[str, str], texts: Mapping[str, str]) -> dict[str, str]:
    """The harness ``served`` with ``texts`` in place of its own. A path that it does not hold is left out: GEPA
    rewrites files and adds none."""
    return {path: texts.get(path, text) for path, text in served.items()}
