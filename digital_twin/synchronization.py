"""Chronology rules for the replay clock."""

from __future__ import annotations

import pandas as pd


class ChronologyError(RuntimeError):
    """A forecast saw information dated after its issue time."""


def assert_issue_is_causal(issue_date, target_date, latest_input_date) -> None:
    issue = pd.Timestamp(issue_date).normalize()
    target = pd.Timestamp(target_date).normalize()
    latest = pd.Timestamp(latest_input_date).normalize()
    if latest > issue:
        raise ChronologyError(
            f"Feature time {latest.date()} is after issue time {issue.date()} for target {target.date()}"
        )
    if issue >= target:
        raise ChronologyError(
            f"Issue time {issue.date()} is not before target {target.date()}"
        )


def iso_date(value) -> str:
    return pd.Timestamp(value).strftime("%Y-%m-%d")
