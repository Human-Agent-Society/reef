"""Reef contracts shared by producers, consumers and installed programs.

Scenario registration metadata and commit records live in reef.protocol.commits.
Weight layouts and model references live in reef.protocol.weights.
Snapshot locators and manifests live in reef.protocol.snapshot and reef.protocol.components.
Import records from ``reef.protocol.records``. Import messages and field readers from ``reef.protocol.message``, work item
values and contracts from ``reef.protocol.queue``, and operations from their
domain, such as ``reef.protocol.inference`` for serving and inference ownership.
Find the ordered queues, their name index and internal HTTP routes in ``reef.protocol.catalog``.
Protocol modules depend only on each other and the standard library. Storage owns queue operations and leases.
"""
