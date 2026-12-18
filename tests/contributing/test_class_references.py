"""A file outside ``reef/`` names a Reef class through the interface of its package (RFC #2274).

A recipe, a deployment file and a stored setting name a class as ``module:Class``. With the path of the defining
module, a move of the class inside its package breaks each such file. The interface path stays.
"""

from __future__ import annotations

import importlib
import re
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
#: The files that show a user what to write.
PATHS = ("docs", "recipes", "tutorials", ".github", "README.md", "README.zh.md")
REFERENCE = re.compile(r"(?<![\w./-])(reef(?:\.[a-z_][a-z0-9_]*)+):([A-Za-z_]\w*)")
#: References that keep the path of the defining module, each with its reason.
EXCEPTIONS = {
    # An interface that lists a Slime loss function would need Slime at import.
    "reef.train.slime_backend.objectives.sdft.worker:sdft_loss",
    "reef.train.slime_backend.objectives.sdft.worker:sdft_actor_pre_train",
    # The name of an entry point of the package, which SGLang loads. It is not a setting.
    "reef.inference.engines.sglang.plugin:install_sglang_plugin",
}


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


def test_a_reference_outside_reef_names_an_interface() -> None:
    found = references()
    assert len(found) >= 20
    internal = {
        reference: path
        for reference, path in found.items()
        if reference not in EXCEPTIONS
        and not reference.split(":")[0].endswith(".interfaces")
        and not reference.startswith("reef.protocol.")
    }
    assert internal == {}
    assert set(found) >= EXCEPTIONS, "an exception that no file uses: delete it"


def test_each_interface_reference_names_a_listed_name() -> None:
    missing = []
    for reference in references():
        module_name, name = reference.split(":")
        if module_name.endswith(".interfaces") and name not in importlib.import_module(module_name).__all__:
            missing.append(reference)
    assert missing == []
