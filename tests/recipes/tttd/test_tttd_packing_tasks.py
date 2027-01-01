from __future__ import annotations

import hashlib
import importlib.util
import inspect
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
TTTD_HARBOR = REPO_ROOT / "recipes" / "tttd" / "examples" / "tttd" / "harbor"
#: The number of circles of each task.
PACKING_TASKS = {"circle_packing_26": 26, "circle_packing_32": 32}
VALIDATOR_SHA256 = "f7aa4deec93f5bb7c0703df5b29a4aff9c2d9e4f03471ec1911c0e37bf4fb628"


def _load_score(task: str) -> ModuleType:
    path = TTTD_HARBOR / task / "environment" / "score.py"
    spec = importlib.util.spec_from_file_location(f"tttd_{task}_score", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("task", PACKING_TASKS)
def test_packing_validator_source_matches_ttt_discover(task: str) -> None:
    module = _load_score(task)
    source = inspect.getsource(module.validate_packing)

    assert hashlib.sha256(source.encode()).hexdigest() == VALIDATOR_SHA256


@pytest.mark.parametrize(("task", "count"), PACKING_TASKS.items())
def test_packing_grade_verifies_geometry_and_ignores_reported_sum(
    task: str,
    count: int,
    tmp_path: Path,
) -> None:
    centers, radii = _grid_packing(count)
    artifact = tmp_path / "solution.py"
    artifact.write_text(
        "import numpy as np\n\n"
        "def run_packing():\n"
        f"    centers = np.array({centers.tolist()!r}, dtype=np.float64)\n"
        f"    radii = np.array({radii.tolist()!r}, dtype=np.float64)\n"
        "    return centers, radii, -999.0\n"
    )

    result = _load_score(task).grade(artifact)

    assert result["reward"] == pytest.approx(float(np.sum(radii)))
    assert result["valid"] is True
    assert "sum of radii" in result["reason"]


@pytest.mark.parametrize(("task", "count"), PACKING_TASKS.items())
def test_packing_grade_distinguishes_valid_zero_radius_from_invalid(
    task: str,
    count: int,
    tmp_path: Path,
) -> None:
    centers, _radii = _grid_packing(count)
    zero_artifact = tmp_path / "zero.py"
    zero_artifact.write_text(
        "import numpy as np\n\n"
        "def run_packing():\n"
        f"    centers = np.array({centers.tolist()!r}, dtype=np.float64)\n"
        f"    return centers, np.zeros({count}, dtype=np.float64), 0.0\n"
    )
    invalid_artifact = tmp_path / "invalid.py"
    invalid_artifact.write_text("def run_packing():\n    raise RuntimeError('boom')\n")

    scorer = _load_score(task)
    zero_result = scorer.grade(zero_artifact)
    invalid_result = scorer.grade(invalid_artifact)

    assert zero_result["reward"] == 0.0
    assert zero_result["valid"] is True
    assert invalid_result["reward"] == 0.0
    assert invalid_result["valid"] is False


@pytest.mark.parametrize(("task", "count"), PACKING_TASKS.items())
def test_packing_validator_rejects_shape_overlap_boundary_and_nan(
    task: str,
    count: int,
) -> None:
    module = _load_score(task)
    centers, radii = _grid_packing(count)

    assert module.check_packing_correctness(centers, radii, count)
    assert not module.check_packing_correctness(centers[:-1], radii[:-1], count)

    overlapping = centers.copy()
    overlapping[1] = overlapping[0]
    assert not module.validate_packing(overlapping, radii)

    outside = centers.copy()
    outside[0, 0] = 0.0
    assert not module.validate_packing(outside, radii)

    nonfinite = radii.copy()
    nonfinite[0] = np.nan
    assert not module.validate_packing(centers, nonfinite)


def _grid_packing(num_circles: int) -> tuple[np.ndarray, np.ndarray]:
    columns = 8
    rows = 4
    centers = np.array(
        [((column + 0.5) / columns, (row + 0.5) / rows) for row in range(rows) for column in range(columns)][
            :num_circles
        ],
        dtype=np.float64,
    )
    return centers, np.full(num_circles, 0.04, dtype=np.float64)
