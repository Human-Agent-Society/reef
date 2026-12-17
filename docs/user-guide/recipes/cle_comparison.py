"""Compare two SFT updates from a shared checkpoint. Supply all resources at invocation."""

from reef.protocol.recipe import call


async def run(inputs):
    first, second = inputs["batches"]
    if any(
        not isinstance(pair, list)
        or len(pair) != 2
        or any(not isinstance(item, str) or not item.strip() for item in pair)
        for pair in (first, second)
    ):
        raise ValueError("supply two ordered pairs of trajectory set names")
    if len(set(first + second)) != 4:
        raise ValueError("use four distinct trajectory sets")
    evaluation = inputs["evaluation"]
    tasks = evaluation["task_names"]
    if evaluation.get("rollouts_per_task", 1) != 1:
        raise ValueError("this comparison needs one rollout per task")
    if not isinstance(tasks, list) or not tasks or any(not isinstance(t, str) or not t.strip() for t in tasks):
        raise ValueError("supply nonempty task names")
    if ("harness" in evaluation) == ("model" in evaluation):
        raise ValueError("select one harness or model for evaluation")
    if len(set(tasks)) != len(tasks) or "artifact_id" in evaluation:
        raise ValueError("supply distinct held-out tasks and omit artifact_id")
    base = inputs["start"]
    rows = [{"name": "Frozen", "artifact_id": base}]
    for name, batch in [
        ("Shared", first),
        ("Sequential", second),
        ("Replay", [first[-1], second[-1]]),
    ]:
        parent = base if name == "Shared" else rows[1]["artifact_id"]
        job = await call(
            "train",
            text=name,
            session="",
            artifact_id="",
            train_from=parent,
            sets=[{"name": item} for item in batch],
            parameters=inputs["parameters"],
        )
        rows.append(
            {"name": name, "parent": parent, "artifact_id": job["artifact_id"], "job_id": job["job_id"], "sets": batch}
        )

    # Freeze every branch before the first score becomes visible.
    for row in rows:
        result = await call("evaluate", artifact_id=row["artifact_id"], **evaluation)
        reported = result["evaluation"]["scores"]
        if len(reported) != len(tasks):
            raise ValueError("expected one entry per task")
        scores = {item["task"]: item["scores"] for item in reported}
        if set(scores) != set(tasks) or any(len(values) != 1 for values in scores.values()):
            raise ValueError("expected one score for each held-out task")
        values = [scores[task][0] for task in tasks]
        if any(type(value) not in (int, float) for value in values):
            raise ValueError("a missing score cannot count as zero")
        row.update(evaluation_id=result["evaluation_id"], scores=values, mean_score=sum(values) / len(values))
    return {"tasks": tasks, "rows": rows, "branch_difference": rows[3]["mean_score"] - rows[2]["mean_score"]}
