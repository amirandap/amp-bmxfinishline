"""The one place that decides finishing order.

``auto_position`` is the order the pipeline saw riders in and ``manual_position``
is the order a person set.  Neither is a dense rank on its own: rows get
deleted, merged, added by hand, or arrive after somebody has already reordered.
Everything that shows or exports a position must go through ``ranked_arrivals``.
"""

from __future__ import annotations

from collections.abc import Iterable

from sqlalchemy import func
from sqlalchemy.orm import Session

from app.models.tables import Arrival


def _is_ahead(a: Arrival, b: Arrival) -> bool:
    """True when *a* finished before *b*, ignoring manual positions.

    Two camera detections compare by ``auto_position`` because timestamps restart
    when a stream reconnects or a second clip is processed.  A row entered by hand
    has no ``auto_position``, so there the timestamp decides.
    """
    if a.auto_position is not None and b.auto_position is not None:
        return (a.auto_position, a.timestamp_ms, a.id) < (b.auto_position, b.timestamp_ms, b.id)
    return (a.timestamp_ms, a.id) < (b.timestamp_ms, b.id)


def _slot_in(ranked: list[Arrival], row: Arrival) -> None:
    """Insert *row* where it contradicts the fewest rows; the latest such slot wins."""
    row_is_ahead = [_is_ahead(row, other) for other in ranked]
    # Contradictions at slot 0: every row that should have been in front of this one
    cost = best_cost = row_is_ahead.count(False)
    best = 0
    for i, ahead in enumerate(row_is_ahead, start=1):
        cost += 1 if ahead else -1
        if cost <= best_cost:
            best, best_cost = i, cost
    ranked.insert(best, row)


def rank_arrivals(arrivals: Iterable[Arrival]) -> list[Arrival]:
    """Order *arrivals* first to last.  Index + 1 is the position to show.

    Rows a person placed keep their relative order; the others are slotted in
    around them.
    """
    rows = list(arrivals)
    pinned = sorted(
        (a for a in rows if a.manual_position is not None),
        key=lambda a: (a.manual_position, a.timestamp_ms, a.id),
    )
    detected = sorted(
        (a for a in rows if a.manual_position is None and a.auto_position is not None),
        key=lambda a: (a.auto_position, a.timestamp_ms, a.id),
    )
    unplaced = sorted(
        (a for a in rows if a.manual_position is None and a.auto_position is None),
        key=lambda a: (a.timestamp_ms, a.id),
    )
    if pinned:
        ranked, unplaced = pinned, detected + unplaced
    else:
        ranked = detected
    for row in unplaced:
        _slot_in(ranked, row)
    return ranked


def ranked_arrivals(db: Session, race_id: str) -> list[Arrival]:
    """All arrivals of a race that count (not merged away), in finishing order."""
    return rank_arrivals(
        db.query(Arrival).filter(Arrival.race_id == race_id, Arrival.status != "MERGED")
    )


def pin_order(ranked: list[Arrival]) -> None:
    """Freeze *ranked* as the manual order (1..N, no gaps or collisions)."""
    for position, arrival in enumerate(ranked, start=1):
        arrival.manual_position = position


def next_auto_position(db: Session, race_id: str) -> int:
    """``auto_position`` for the next detection.

    One past the highest used, not the row count: after a delete the count would
    hand out a number that is already taken.
    """
    highest = db.query(func.max(Arrival.auto_position)).filter(Arrival.race_id == race_id).scalar()
    return (highest or 0) + 1
