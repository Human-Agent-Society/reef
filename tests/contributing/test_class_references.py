"""A file outside ``reef/`` names a Reef class through a public place of Reef (RFC #2274, RFC #2285).

A recipe, a deployment file and a stored setting name a class as ``module:Class``. With the path of the defining
module, a move of the class breaks each such file. The module of its plugin kind (``reef.plugins.<kind>``),
``reef.assembly`` and ``reef.protocol`` stay.
"""

from __future__ import annotations

import importlib
import re
import subprocess
from functools import cache
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
#: The files that show a user what to write.
PATHS = ("docs", "recipes", "tutorials", ".github", "README.md", "README.zh.md")
REFERENCE = re.compile(r"(?<![\w./-])(reef(?:\.[a-z_][a-z0-9_]*)+):([A-Za-z_]\w*)")
#: References that keep the path of the defining module, each with its reason.
EXCEPTIONS = {
    # A kind that lists a Slime loss function would need Slime at import.
    "reef.train.slime_backend.objectives.sdft.worker:sdft_loss",
    "reef.train.slime_backend.objectives.sdft.worker:sdft_actor_pre_train",
    # The name of an entry point of the package, which SGLang loads. It is not a setting.
    "reef.inference.engines.sglang.plugin:install_sglang_plugin",
}


@cache
def references() -> dict[str, str]:
    """Each Reef reference of the tracked files under ``PATHS``, with the first file that has it."""
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--", *PATHS], cwd=REPO_ROOT, capture_output=True, text=True, check=True, timeout=60
    )
    found: dict[str, str] = {}
    for path in filter(None, listed.stdout.split("\0")):
        try:
            text = (REPO_ROOT / path).read_text(encoding="utf-8")
        except (UnicodeDecodeError, FileNotFoundError, IsADirectoryError):
            continue  # a binary file, or a link that this checkout lacks
        for match in REFERENCE.finditer(text):
            found.setdefault(f"{match.group(1)}:{match.group(2)}", path)
    return found


def is_public(module_name: str) -> bool:
    """Whether ``module_name`` is a public place of Reef: a plugin kind, the assembly or the protocol."""
    return module_name == "reef.assembly" or module_name.startswith(("reef.plugins.", "reef.protocol."))


def test_a_reference_outside_reef_names_a_public_place() -> None:
    found = references()
    assert len(found) >= 15
    internal = {
        reference: path
        for reference, path in found.items()
        if reference not in EXCEPTIONS and not is_public(reference.split(":")[0])
    }
    assert internal == {}
    assert set(found) >= EXCEPTIONS, "an exception that no file uses: delete it"


def test_each_public_reference_names_a_listed_name() -> None:
    missing = []
    for reference in references():
        module_name, name = reference.split(":")
        module = importlib.import_module(module_name) if is_public(module_name) else None
        if module is not None and name not in getattr(module, "__all__", vars(module)):
            missing.append(reference)
    assert missing == []
