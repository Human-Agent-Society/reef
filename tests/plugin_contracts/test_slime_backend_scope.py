from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


NATIVE = "reef/train/slime_backend/objectives/native.py"
TASK_ROLLOUTS = "reef/train/slime_backend/fully_async_tasks.py"


def files_naming(text: str) -> set[str]:
    return {
        str(path.relative_to(ROOT))
        for path in (ROOT / "reef").rglob("*.py")
        if text in path.read_text(encoding="utf-8")
    }


def test_reef_never_wires_the_internal_rollout_stack() -> None:
    # Reef supplies the batches of trajectory jobs externally and never calls the
    # runtime's rollout generation package. The rollouts of a dataset job and a
    # task job are Slime's own, through its rollout manager (RFC #1041). The slime
    # family's checks name Slime's default rollout function as a string: a task job
    # refuses another one, and startup checks the step size of its rollouts.
    # The one exception is the function of overlapping task jobs (RFC #2308), which
    # Slime's rollout manager loads by its path. No module of Reef imports it.
    assert files_naming("slime.rollout") == {NATIVE, TASK_ROLLOUTS}
    source = (ROOT / NATIVE).read_text(encoding="utf-8")
    assert source.count("slime.rollout") == 1 and "import slime" not in source and "from slime" not in source
    assert files_naming("fully_async_tasks") == {NATIVE}
