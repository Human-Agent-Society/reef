"""Wire header names for ``x-reef-*`` HTTP requests and responses.

Harnesses, adapters, clients and services share these constants. This module
imports no other package.
"""

#: The request header that names the scenario of a request.
SCENARIO_HEADER = "x-reef-scenario"
#: The request header that marks an inference call of a rollout that Reef runs itself. The service
#: serves the call from the scenario's snapshot as it serves any other, keeps no record of it, and returns the
#: response with its training block. Such a rollout is not user data, so it never becomes a record.
ROLLOUT_HEADER = "x-reef-rollout"

#: Harness-stamped side-channel context. The
#: service carries each pair through to the INFERENCE record so a reader
#: of the records can correlate on it, and reads no value itself. Header-free correlation stays the
#: fallback; a tag is what a harness offers when its agent does not resend
#: the transcript it is continuing.
TAG_HEADER_PREFIX = "x-reef-tag-"
#: The receipt of the earlier call of the same scenario that a model call follows (RFC #1964). The service keeps it in
#: the record as ``metadata.parent``; the store links the call to that call when the content continues it.
PARENT_HEADER = "x-reef-parent"

#: A client's identifier of a conversation, which keeps the conversation on one artifact of a traffic split.
SESSION_KEY_HEADER = "x-reef-session-key"
#: The header that carries the ID of the request's record.
RECORD_HEADER = "x-reef-agent-record-id"
#: The header that carries the ID of the artifact that answered.
ARTIFACT_HEADER = "x-reef-artifact-id"
#: Optional strict-call headers: the selected binding and the caller's attempt identifier.
BINDING_HEADER = "x-reef-binding-id"
ATTEMPT_HEADER = "x-reef-attempt-id"
#: The client appends the record of a stream that it cuts itself, so the replica records no such stream.
CLIENT_RECORDS_CUT_HEADER = "x-reef-client-records-cut"

#: The request header with the engine-side name of the weights that a request selects. A remote inference
#: component that keeps each request on its weights admits the request only while it serves that name.
SERVED_MODEL_HEADER = "x-reef-served-model"

__all__ = [
    "ARTIFACT_HEADER",
    "ATTEMPT_HEADER",
    "BINDING_HEADER",
    "CLIENT_RECORDS_CUT_HEADER",
    "PARENT_HEADER",
    "RECORD_HEADER",
    "ROLLOUT_HEADER",
    "SCENARIO_HEADER",
    "SERVED_MODEL_HEADER",
    "SESSION_KEY_HEADER",
    "TAG_HEADER_PREFIX",
]
