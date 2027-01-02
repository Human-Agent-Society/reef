"""Rendered native host directories, built before replacing the active mount."""

import shutil
import threading
from collections.abc import Sequence
from pathlib import Path

from reef.harness.adapters.descriptor import AdapterDescriptor
from reef.harness.runners.native.host import NativeHost
from reef.harness.runners.native.selftools import HostTool
from reef.harness.runners.native.serve_types import _Pending
from reef.harness.tree.render import render_tree
from reef.harness.tree.tree import HarnessTree


class HostMounts:
    """The rendered host directories of one resident native server.

    ``root`` is a Path and ``descriptor`` is the native adapter descriptor.
    ``mount_count`` starts at zero and counts rendered build attempts. Each
    attempt uses root/<count>. A failed build removes its directory.
    ``current_directory`` and ``current_host`` are both None until the first
    successful mount; afterward they name that mount and its loaded host.
    ``live_tree`` is empty before that mount and is its source tree afterward.
    ``trial_backup`` preserves the served ``(host, directory, tree)`` while a
    trial overlay is active so rollback restores it without re-rendering.
    A successful mount replaces these values before removing the old
    directory. The server serializes mounts and cleanup with turns; ``lock``
    protects ``mount_count`` when candidate builds run off the turn lock.
    ``clear`` removes the root without changing the in-memory host.
    """

    def __init__(self, root: Path, descriptor: AdapterDescriptor) -> None:
        if not isinstance(root, Path):
            raise TypeError("mount root must be a Path")
        if not isinstance(descriptor, AdapterDescriptor) or descriptor.name != "native":
            raise ValueError("host mounts require the native adapter descriptor")
        self.root = root
        self.descriptor = descriptor
        self.mount_count = 0
        self.lock = threading.Lock()
        self.current_directory: Path | None = None
        self.current_host: NativeHost | None = None
        self.live_tree = HarnessTree({})
        self.trial_backup: tuple[NativeHost, Path, HarnessTree] | None = None

    @property
    def host(self) -> NativeHost:
        """Return the active host; raise RuntimeError before a successful mount."""
        if self.current_host is None:
            raise RuntimeError("no native host is mounted")
        return self.current_host

    def replace(self, host: NativeHost, directory: Path, tree: HarnessTree) -> None:
        """Activate a built host and its source tree, then remove the previous and any backed-up directory."""
        previous = self.current_directory
        backup = self.trial_backup
        self.trial_backup = None
        self.current_host, self.current_directory, self.live_tree = host, directory, tree
        if previous is not None and previous != directory:
            shutil.rmtree(previous, ignore_errors=True)
        if backup is not None and backup[1] != directory and backup[1] != previous:
            shutil.rmtree(backup[1], ignore_errors=True)

    def enter_trial(self, host: NativeHost, directory: Path, tree: HarnessTree) -> None:
        """Activate a trial host while preserving the served host and directory for fast rollback."""
        previous = self.current_directory
        if self.trial_backup is None and self.current_host is not None and previous is not None:
            self.trial_backup = (self.current_host, previous, self.live_tree)
            self.current_host, self.current_directory, self.live_tree = host, directory, tree
        else:
            self.current_host, self.current_directory, self.live_tree = host, directory, tree
            if previous is not None and previous != directory:
                shutil.rmtree(previous, ignore_errors=True)

    def exit_trial(self) -> bool:
        """Restore the preserved served host in O(1); return whether a backup was restored."""
        backup = self.trial_backup
        if backup is None:
            return False
        trial_dir = self.current_directory
        self.current_host, self.current_directory, self.live_tree = backup
        self.trial_backup = None
        if trial_dir is not None and trial_dir != backup[1]:
            shutil.rmtree(trial_dir, ignore_errors=True)
        return True

    def build(self, tree: HarnessTree, tools: Sequence[HostTool]) -> tuple[NativeHost, Path]:
        """Render and load a candidate with built-in tools, removing its directory on failure.

        Return its host and directory without activating them. A tree tool
        that conflicts with a built-in tool fails to load.
        """
        files = render_tree(tree, self.descriptor)
        with self.lock:
            self.mount_count += 1
            directory = self.root / str(self.mount_count)
        shutil.rmtree(directory, ignore_errors=True)
        try:
            for relative, text in files.items():
                path = directory / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")
            host = NativeHost.from_root(directory / "native")
            for tool in tools:
                host.add_tool(tool)
        except BaseException:
            shutil.rmtree(directory, ignore_errors=True)
            raise
        return host, directory

    def clear(self) -> None:
        """Remove all rendered directories, including any left by a stopped process."""
        self.trial_backup = None
        shutil.rmtree(self.root, ignore_errors=True)


class MountQueue:
    """The latest request and the release generations, guarded by the server state lock.

    The watch announces each head once. If the latest mount fails after a newer request
    displaced a watched head, return the newest displaced head so the watch can retry it.
    Older mounts can finish preparing or settle out of order.
    """

    def __init__(self) -> None:
        self.pending: _Pending | None = None
        self.next_generation = 0
        self.mounted_generation = 0
        self.failed_generation = 0
        self.replaced_head: str | None = None
        self.replaced_generation = 0

    def enqueue(self, request: _Pending) -> _Pending | None:
        """Assign the next generation and return a displaced request for settlement."""
        self.next_generation += 1
        request.generation = self.next_generation
        previous, self.pending = self.pending, request
        return previous

    def take(self) -> _Pending | None:
        request, self.pending = self.pending, None
        return request

    def refusal(self, request: _Pending) -> str | None:
        """A preparation racing with a newer request cannot replace it or its mounted host."""
        if self.pending is not None:
            return f"superseded by {self.pending.artifact_id}"
        if request.generation < self.next_generation or request.generation <= self.mounted_generation:
            return "superseded by a newer mount"
        return None

    def settled(self, request: _Pending, mounted: bool) -> str | None:
        """Return the head to announce again if the latest request has failed."""
        if mounted:
            if request.generation >= self.replaced_generation:
                self.replaced_head = None
        else:
            self.failed_generation = max(self.failed_generation, request.generation)
            oldest_generation = max(self.mounted_generation, self.replaced_generation)
            if request.watched and oldest_generation < request.generation < self.next_generation:
                self.replaced_head, self.replaced_generation = request.artifact_id, request.generation
        if self.failed_generation != self.next_generation:
            return None
        lost_head, self.replaced_head = self.replaced_head, None
        return lost_head
