"""Every cleanup decision is made on the latest inventory."""

import math
from pathlib import Path
from unittest.mock import patch

from hypothesis import given
from hypothesis import strategies as st

from reef.routing.managed.containers import ContainerInventory, ContainerState
from reef.routing.managed.docker_compose import DockerComposeRuntime
from reef.routing.managed.registry import DeploymentOwnership


# Fixes: 3a193cf01
@given(
    st.sampled_from(["running", "paused", "stopped"]),
    st.sampled_from(["running", "paused", "stopped", "gone"]),
    st.integers(1, 500),
)
def test_remove_uses_the_new_inventory_even_if_the_container_disappears(before, after, tenths):
    def inventory(state):
        containers = (
            ()
            if state == "gone"
            else (ContainerState("router", "semantic-router", state != "stopped", "none", state == "paused"),)
        )
        return ContainerInventory(containers, ())

    runtime = DockerComposeRuntime()
    owner = DeploymentOwnership("test-routing", "a" * 32, "generation", Path("/example"))
    views = [inventory(state) for state in [before, after, "gone", "gone"]]
    with (
        patch.object(runtime, "inspect", side_effect=views),
        patch.object(runtime, "mutate") as mutation,
        patch.object(runtime, "mutation_pending", return_value=False),
    ):
        runtime.remove(owner, tenths / 10)
    expected = []
    if after == "paused":
        expected.append(["unpause", "router"])
    if after in ("running", "paused"):
        expected.append(["stop", "--time", str(math.ceil(tenths / 10)), "router"])
    if after != "gone":
        expected.append(["container", "rm", "--force", "--volumes", "router"])
    assert [item.args[0] for item in mutation.call_args_list] == expected
