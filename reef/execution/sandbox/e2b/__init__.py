"""E2B program execution and the Harbor environment for E2B trials.

Programs use ``executor`` without loading Harbor. New Harbor configurations name the class in ``trial``.
"""


def __getattr__(name: str) -> type:
    """Harbor imports these two names directly from saved trial configurations."""
    if name not in {"E2BTrialEnvironment", "KillOnTimeoutE2BEnvironment"}:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from reef.execution.sandbox.e2b.trial import E2BTrialEnvironment

    return E2BTrialEnvironment
