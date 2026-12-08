"""Errors shared by the engine and the parts."""


class OutOfBlocks(Exception):
    """The block pool has no free block."""
