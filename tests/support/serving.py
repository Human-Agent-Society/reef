"""Serving backend doubles and waits for the inference worker's published routes."""

import time

from reef.control.dispatcher import Dispatcher
from reef.core.artifact_selection import ArtifactSelection
from reef.core.served_models import ServedBesideArtifact
from reef.inference.interfaces import InferenceBackend
from reef.storage.coordination.served_models import SERVE_KIND_CONTRACT, ServePayload, ServeRequest


class Engines(InferenceBackend):
    """Serving engines that record each control call.

    ``misreport`` names a version they report after a load; ``dead`` is the
    number of engines the next ``recover`` replaces.
    """

    def __init__(self) -> None:
        self.events: list = []
        self.versions = ["boot"]
        self.misreport: str | None = None
        self.dead = 0

    def load_weight_files(self, files, *, adapter_name, runtime_load_id):
        self.events.append(("load", files.layout, adapter_name, runtime_load_id, files.path))
        self.versions = [runtime_load_id if self.misreport is None else self.misreport]

    def initialize_version(self, runtime_load_id):
        self.events.append(("initialize", runtime_load_id))
        self.versions = [runtime_load_id]

    def inference_url(self):
        return "http://component.example"

    def runtime_load_ids(self):
        return list(self.versions)

    def pause(self):
        self.events.append("pause")

    def resume(self):
        self.events.append("resume")

    def recover(self):
        replaced, self.dead = self.dead, 0
        self.events.append(("recover", replaced))
        return replaced

    def abort(self):
        self.events.append("abort")
        self.dead = 2

    def unload_adapter(self, name):
        self.events.append(("unload", name))

    def loads(self) -> list:
        return [event for event in self.events if event[0] == "load"]


def serve_payload(
    artifact_id: str,
    *,
    aliases: tuple[str, ...] = (),
    beside: tuple[str, ...] = (),
    serving_config: dict | None = None,
    component: str = "weights",
) -> ServePayload:
    """A serving request for ``artifact_id``, selected alone as ``component``, with each artifact ID of ``beside``
    served beside it from the same component."""
    return ServePayload(
        ServeRequest(
            artifact_id,
            ArtifactSelection({component: artifact_id}),
            aliases,
            {name: ServedBesideArtifact(component, name, ArtifactSelection({component: name})) for name in beside},
            {} if serving_config is None else serving_config,
        )
    )


def wait_for_serving(dispatcher: Dispatcher, scenario: str = "math") -> None:
    """Wait for the current selection's published routes, or report its startup failure."""
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        item = dispatcher.coordination.served_models.current_request(scenario)
        selected = dispatcher.get_or_create_scenario(scenario).artifact_selection()
        request = None if item is None else SERVE_KIND_CONTRACT.payload_of(item).request
        if item is not None and request is not None and request.selection == selected:
            if item.state == "finished":
                return
            if item.state == "failed":
                raise AssertionError(f"inference startup failed: {item.error}")
        time.sleep(0.01)
    raise AssertionError(f"inference did not publish the selection for {scenario}")
