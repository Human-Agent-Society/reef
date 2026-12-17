"""Train from one existing trajectory set or collect a new one, then wait for a decision."""

from reef.protocol.recipe import call


async def run(inputs):
    model = inputs["start"]
    if "set" in inputs:
        name = inputs["set"]
    else:
        rollout = await call("rollout", artifact_id=model, task_names=inputs["tasks"], harness=inputs["harness"])
        processed = await call("process", evaluation_id=rollout["evaluation_id"], name="experience")
        name = processed["set"]
    job = await call("train", train_from=model, sets=[{"name": name}], text="Fit", session="", artifact_id="")
    decision = await call("command.wait", reason="Choose whether to score the candidate")
    if decision["command"] == "finish":
        return job["artifact_id"]
    return await call(
        "evaluate",
        artifact_id=job["artifact_id"],
        task_names=decision["arguments"]["tasks"],
        harness=inputs["harness"],
    )
