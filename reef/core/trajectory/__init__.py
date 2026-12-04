"""Agent trajectories in ATIF: how Reef builds, links and renders them.

``payloads`` turns the payload of one model call into ATIF and back. ``index`` links the model calls of one scenario
into trajectories. ``atif`` builds a trajectory from its calls and reads values from it. ``rendering`` renders a
trajectory into the token IDs that a training component trains.

This package exports nothing: import each module directly.
"""
