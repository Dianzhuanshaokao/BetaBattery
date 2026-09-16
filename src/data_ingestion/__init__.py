"""Data-ingestion contracts shared by dataset download and preprocessing tools."""

from .vito_manifest import load_source_manifest

__all__ = ["load_source_manifest"]
