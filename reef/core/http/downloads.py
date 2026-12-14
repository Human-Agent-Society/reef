"""The shared lifetime limit for signed artifact and data download links."""

#: The most seconds that a signed download URL stays valid.
MAX_DOWNLOAD_URL_SECONDS = 24 * 3600

__all__ = ["MAX_DOWNLOAD_URL_SECONDS"]
