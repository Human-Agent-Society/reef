"""Compatibility imports for request readers now owned by reef.protocol.training."""

from reef.protocol.training import SourceCounts, TrainingSource, command_sets, request_sets, source_fields
from reef.protocol.training.requests import (
    CLIENT_WORD,
    COMMAND_NAME,
    MAX_CLIENT_COMMANDS,
    MAX_PARAMETERS_BYTES,
    ClientReport,
    SourceMembers,
    TrainingRequest,
    parse_client,
    read_members,
    request_from_parameters,
    request_parameter,
)

__all__ = [
    "CLIENT_WORD",
    "COMMAND_NAME",
    "MAX_CLIENT_COMMANDS",
    "MAX_PARAMETERS_BYTES",
    "ClientReport",
    "SourceCounts",
    "SourceMembers",
    "TrainingRequest",
    "TrainingSource",
    "command_sets",
    "parse_client",
    "read_members",
    "request_from_parameters",
    "request_parameter",
    "request_sets",
    "source_fields",
]
