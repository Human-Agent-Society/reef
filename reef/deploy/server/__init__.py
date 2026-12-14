"""Service startup for ``reef serve``.

``services`` selects one process by name. Each builder implements ``services.ServiceApp``.
``startup`` builds the shared dispatcher, configured stores, recipe and applications.
``serving`` resolves the model serving settings. The Data Service lives in ``reef.data``.

Import each module directly. Importing this package starts no process.
"""
