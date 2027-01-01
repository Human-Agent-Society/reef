"""Exercise the shipped shell launcher with the service and recipe commands replaced by local recorders."""

import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st


# Fixes: 8d8f99c93
@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(
    st.lists(st.from_regex("/[a-zA-Z0-9 _-]{1,12}", fullmatch=True), min_size=1, max_size=5),
    st.sampled_from(["circle_packing_26", "circle_packing_32", "erdos_min_overlap"]),
)
def test_tttd_launcher_preserves_image_import_paths(paths, task):
    source = Path(__file__).resolve().parents[3] / "recipes/tttd/examples/tttd/run.sh"
    with TemporaryDirectory() as directory:
        root = Path(directory)
        shutil.copy(source, root / "run.sh")
        (root / "work/model").mkdir(parents=True)
        (root / "work/model/config.json").write_text("{}")
        (root / "work" / task).mkdir()
        (root / "work" / task / "token").write_text("local-test")
        recorder = """
python3() {
    if [[ "$1" == "-m" && "$2" == "reef" ]]; then
        printf '%s' "$PYTHONPATH" > service-path
        printf '%s' "$TTTD_STATE_DIR" > state-path
        touch ready
    elif [[ "$1" == "../start_recipe.py" ]]; then
        printf '%s' "$2" > scenario
        printf '%s' "$PYTHONPATH" > recipe-path
    elif [[ "$1" == "run.py" ]]; then
        printf '%s' "$PYTHONPATH" > runner-path
    fi
}
hostname() { echo 127.0.0.1; }
curl() {
    for i in {1..200}; do
        if [[ -e ready ]]; then return 0; fi
        sleep 0.01
    done
    return 1
}
source ./run.sh
"""
        subprocess.run(
            ["bash", "-c", recorder],
            cwd=root,
            check=True,
            timeout=10,
            env={**os.environ, "PYTHONPATH": ":".join(paths), "TTTD_TASK": task},
        )
        assert (root / "service-path").read_text().split(":")[-len(paths) :] == paths
        assert (root / "scenario").read_text() == "tttd-" + task.replace("_", "-")
        assert Path((root / "state-path").read_text()) == root / "work" / task
        assert (
            (root / "recipe-path").read_text()
            == (root / "runner-path").read_text()
            == (root / "service-path").read_text()
        )
