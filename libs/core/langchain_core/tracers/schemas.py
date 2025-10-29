"""Tracer를 위한 스키마입니다."""

from __future__ import annotations

from langsmith import RunTree

# Begin V2 API Schemas


Run = RunTree  # For backwards compatibility

__all__ = [
    "Run",
]
