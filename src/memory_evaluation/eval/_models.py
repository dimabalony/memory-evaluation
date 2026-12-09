"""Compose explicit host history metadata with memory-owned tables."""

from sqlalchemy import MetaData, Table

from memory_evaluation._recoleva import sdk_module

compose_metadata = sdk_module("storage").compose_metadata


def metadata(history_table: Table) -> MetaData:
    """Evaluation owns its history adapter; storage never imports application models."""
    target = compose_metadata(MetaData())
    history_table.to_metadata(target)
    return target
