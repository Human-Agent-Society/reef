"""Control HTTP endpoints and the application used by combined deployments.

``app`` creates the combined, Control and Harness apps. ``routes`` handles public
requests, including reads shared with the Data Service. ``pages`` renders the
harness pages. ``request_handling`` translates headers and bodies into calls to
the dispatcher, and adapts a dispatcher's records for routed inference.

This is an entry layer. Scenario operations, training decisions and background
workers live outside this package and do not import it. Shared HTTP support
lives in ``reef.core.http``. Model endpoints live in ``reef.inference.api``.
"""
