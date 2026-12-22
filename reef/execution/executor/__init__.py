"""Backend-neutral worker launch, control RPC, and result handling.

Executors coordinate workers; tensor collectives and checkpoint semantics stay
with the training or serving backend. Importing this package does not load Ray.
"""
