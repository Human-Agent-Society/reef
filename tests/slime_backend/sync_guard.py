"""CPU-runnable guard that fails on PyTorch host-synchronization ops such as ``.item()`` and ``bool(tensor)``."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
from torch.utils._python_dispatch import TorchDispatchMode

FORBIDDEN_SYNC_OPS = frozenset(
    {
        torch.ops.aten._local_scalar_dense.default,
        torch.ops.aten.nonzero.default,
    }
)


class HostSyncError(AssertionError):
    """Raised when code inside ``forbid_host_sync`` invokes a host-synchronizing ATen op."""


class HostSyncGuardMode(TorchDispatchMode):
    """Dispatch mode that rejects ATen ops whose outputs force a device-to-host synchronization.

    Values: no mutable state. Purpose: tests of GPU-oriented tensor functions (for example SAO GAE) enter it
    through ``forbid_host_sync`` to prove no ``.item()``, scalar ``bool(tensor)``, or ``nonzero()`` runs.
    """

    def __torch_dispatch__(
        self,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        if func in FORBIDDEN_SYNC_OPS:
            raise HostSyncError(f"forbidden host-synchronizing ATen op: {func}")
        return func(*args, **(kwargs or {}))


@contextmanager
def forbid_host_sync() -> Iterator[None]:
    """Raise ``HostSyncError`` if code in the context executes a host-synchronizing ATen op."""
    with HostSyncGuardMode():
        yield
