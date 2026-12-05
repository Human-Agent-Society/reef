"""Shared job scheduling, process ownership, worker executors and sandbox execution.

``owner_guard`` is a script that runs one command and retires its process group
when the command's owner goes away. ``lifecycle`` defines the non-generic Execution control interface using only
the standard library. ``processes`` uses it for local child ownership. ``listener`` binds a
server's port before its address is published and passes the listening socket to the child that serves on it. ``jobs`` schedules asynchronous work and composes process
scopes for cleanup. ``sandbox`` implements program execution, isolation,
remote sessions and file transfer. ``executor`` launches the workers of the
training and inference components and calls them over RPC. Jobs and sandbox
adapters depend on processes; processes depends on neither. Business callers construct commands
and interpret results outside this package.
"""
