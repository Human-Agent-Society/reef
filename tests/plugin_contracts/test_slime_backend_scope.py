from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_reef_never_wires_the_internal_rollout_stack() -> None:
    # Reef supplies the batches of trajectory jobs externally and never calls the
    # runtime's rollout generation package. The rollouts of a dataset job and a
    # task job are Slime's own, through its rollout manager (RFC #1041). The slime
    # family's checks name Slime's default rollout function as a string: a task job
    # refuses another one, and startup checks the step size of its rollouts.
    offenders = [
        str(path.relative_to(ROOT))
        for path in (ROOT / "reef").rglob("*.py")
        if "slime.rollout" in path.read_text(encoding="utf-8")
    ]
    assert offenders in ([], ["reef/train/slime_backend/objectives/native.py"]), offenders
    source = (ROOT / "reef/train/slime_backend/objectives/native.py").read_text(encoding="utf-8")
    assert source.count("slime.rollout") == 1 and "import slime" not in source and "from slime" not in source
