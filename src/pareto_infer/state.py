"""Experiment states. The supervisor is the only writer."""

from __future__ import annotations

from enum import Enum


class ExperimentState(str, Enum):
    PLANNED = "PLANNED"
    EDITING = "EDITING"
    COMMITTED = "COMMITTED"
    VALIDATING = "VALIDATING"
    SMOKE_TEST = "SMOKE_TEST"
    SCREENING = "SCREENING"
    CONFIRMING = "CONFIRMING"
    KEPT = "KEPT"
    DISCARDED = "DISCARDED"
    UNCERTAIN = "UNCERTAIN"
    FAILED = "FAILED"
    ARCHIVED = "ARCHIVED"


TERMINAL = {
    ExperimentState.KEPT,
    ExperimentState.DISCARDED,
    ExperimentState.UNCERTAIN,
    ExperimentState.FAILED,
    ExperimentState.ARCHIVED,
}

# A crash while the row is in one of these must not become a keep.
INTERRUPTABLE = {
    ExperimentState.PLANNED,
    ExperimentState.EDITING,
    ExperimentState.COMMITTED,
    ExperimentState.VALIDATING,
    ExperimentState.SMOKE_TEST,
    ExperimentState.SCREENING,
    ExperimentState.CONFIRMING,
}
