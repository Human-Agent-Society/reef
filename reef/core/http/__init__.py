"""Common HTTP support for the services.

``web`` registers public routes and builds an authenticated aiohttp application. ``auth``, ``cors`` and ``errors``
apply credential, browser and error handling rules. ``payload`` reads JSON bodies
with optional upload admission checks. ``wire`` defines request headers and reports.
``origins`` checks browser origins, loopback hosts and the URLs of services that receive a token. ``auth`` also
holds the lifetime limit of a signed download link (``MAX_DOWNLOAD_URL_SECONDS``).

``routes`` checks declarations for ``public``, ``resources`` (Data), ``remote`` and ``generator``. ``public`` lists
each route of Reef's public API with its access and the credentials that open it (``PublicRoute``); ``auth`` reads
them from there. ``generator``
also encodes a task's files for a Harbor task digest (``task_document``).
``commands`` declares recipe endpoints. ``data``, ``scenarios`` and ``records`` provide request and response codecs.

Import the needed module directly. Loading this package does not load aiohttp
or any service implementation.
"""
