"""Compatibility imports for the data and data_sync queues in reef.core.work.data."""

from reef.core.work import data
from reef.core.work.data import (
    ARTIFACT_COPY_KIND,
    ARTIFACT_COPY_KIND_CONTRACT,
    DATA_CONTRACT,
    DATA_EXPORT_KIND,
    DATA_EXPORT_KIND_CONTRACT,
    DATA_IMPORT_KIND,
    DATA_IMPORT_KIND_CONTRACT,
    DATA_QUEUE,
    DATA_SYNC_CONTRACT,
    DATA_SYNC_KIND,
    DATA_SYNC_KIND_CONTRACT,
    DATA_SYNC_QUEUE,
    IMPORT_ITEM_KINDS,
    DataExportRequest,
    DataImportRequest,
    DataSyncRequest,
    ExportResult,
    ItemCount,
)

EXPORT_OPTIONAL_KEYS = data.EXPORT_OPTIONAL_KEYS
URI_ERROR = data.URI_ERROR
IMPORT_KEYS_ERROR = data.IMPORT_KEYS_ERROR
IMPORT_KIND_ERROR = data.IMPORT_KIND_ERROR
EXPORT_KEYS_ERROR = data.EXPORT_KEYS_ERROR
EXPORT_IDS_ERROR = data.EXPORT_IDS_ERROR
EXPORT_KIND_ERROR = data.EXPORT_KIND_ERROR
EXPORT_SCENARIO_ERROR = data.EXPORT_SCENARIO_ERROR
transfer_uri = data.transfer_uri
request_body = data.request_body
ITEM_KINDS = data.ITEM_KINDS
ItemKind = data.ItemKind
MAX_QUERY_LIMIT = data.MAX_QUERY_LIMIT

__all__ = [
    "ARTIFACT_COPY_KIND",
    "ARTIFACT_COPY_KIND_CONTRACT",
    "DATA_CONTRACT",
    "DATA_EXPORT_KIND",
    "DATA_EXPORT_KIND_CONTRACT",
    "DATA_IMPORT_KIND",
    "DATA_IMPORT_KIND_CONTRACT",
    "DATA_QUEUE",
    "DATA_SYNC_CONTRACT",
    "DATA_SYNC_KIND",
    "DATA_SYNC_KIND_CONTRACT",
    "DATA_SYNC_QUEUE",
    "IMPORT_ITEM_KINDS",
    "DataExportRequest",
    "DataImportRequest",
    "DataSyncRequest",
    "ExportResult",
    "ItemCount",
]
