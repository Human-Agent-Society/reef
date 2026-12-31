"""The Semantic Router integration: a scenario's requests go to external models that a router selects.

``manifest`` reads and checks the routing manifest of a deployment, and validates each request against it before
scenario resolution. ``selection`` defines ``TargetSelector``, which picks the target of an automatic request.
``preview`` is its implementation: it asks the Semantic Router which target the request selects.

``managed`` runs the Semantic Router of a managed deployment: its settings, its configuration, its containers, its
policy updates and its controller.

``lifecycle`` supervises admission, publication and shutdown in managed deployments.
Neither service HTTP entry package is imported here. The routed chat route,
the routed inference and ``reef serve`` use these modules, and ``reef.deploy.routing.cli`` holds the commands.

Import each module directly; this package exports nothing, so importing it never loads the controller.
"""
