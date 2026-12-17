"""Common HTTP support for the services.

``web`` registers public routes and builds an authenticated aiohttp application. ``auth``, ``cors`` and ``errors``
apply credential, browser and error handling rules. ``payload`` reads JSON bodies
with optional upload admission checks. ``wire`` re-exports request headers and reports.
``origins`` and ``downloads`` provide settings shared with non-HTTP callers.

Import the needed module directly. Loading this package does not load aiohttp
or any service implementation.
"""
