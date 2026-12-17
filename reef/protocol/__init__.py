"""Reef contracts shared by producers, consumers and installed programs.

Import messages and field readers from ``reef.protocol.message``, work item
values and contracts from ``reef.protocol.queue``, and operations from their
domain, such as ``reef.protocol.inference`` for serving and inference ownership.
Protocol modules depend only on each other and the standard library. Storage owns queue operations and leases.
"""
