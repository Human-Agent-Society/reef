"""Service startup for ``reef serve``.

``services`` selects one process by name, or the combined application (``build_app``). Each builder implements
``services.ServiceApp``.
``startup`` builds the shared dispatcher, configured stores, recipe and applications.
``serving`` resolves the model serving settings. ``service_contracts`` describes each service and each work
queue between them; the services reference of the documentation is generated from it. The Data Service lives in
``reef.data``.

Import each module directly. Importing this package starts no process.
"""
