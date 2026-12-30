"""The Semantic Router of a managed deployment: Reef starts it, watches it, updates its policy and stops it.

    settings: Validated settings of the router, and the settings of the Reef server that its controller reads.
    renderer: The router configuration and Compose file of one generation.
    registry: Per-user deployment ownership and its lock.
    containers: Docker Compose commands, events and bounded CLI processes.
    reef_lifecycle_client: The private Unix-socket client of the REEF child's lifecycle.
    policy: The router's management API and the policy-update journal.
    deployment_controller: Startup, observation, recovery and shutdown.
    deployment_controller_policy: Policy verification, rendering, replacement and rollback.

Import each module directly; this package exports nothing, so importing it never loads the controller.
"""
