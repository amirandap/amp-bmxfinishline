"""Export endpoints – CSV and JSON."""

from __future__ import annotations

import csv
import io
import re
import unicodedata
from urllib.parse import quote

from fastapi import APIRouter, Depends, Response
from sqlalchemy.orm import Session

from app.api.common import get_race_or_404
from app.models import get_db
from app.models.ranking import ranked_arrivals
from app.models.tables import Race

router = APIRouter(prefix="/races/{race_id}", tags=["export"])

# New columns go at the end: people have spreadsheets built on the existing order
_COLUMNS = [
    "position", "bib", "timestamp_ms", "confidence", "status",
    "auto_position", "manual_position", "arrival_id",
    "time", "gap_to_winner",
]


def _format_ms(ms: float) -> str:
    """65250.4 → "1:05.250"; with hours when there are any."""
    total = round(abs(ms))
    minutes, millis = divmod(total, 60_000)
    hours, minutes = divmod(minutes, 60)
    text = f"{minutes}:{millis / 1000:06.3f}"
    if hours:
        text = f"{hours}:{minutes:02d}:{millis / 1000:06.3f}"
    # A manual reorder can put a later timestamp first, which makes gaps negative
    return f"-{text}" if ms < 0 and total else text


def _results(db: Session, race: Race) -> list[dict]:
    arrivals = ranked_arrivals(db, race.id)
    winner_ms = arrivals[0].timestamp_ms if arrivals else 0.0
    return [
        {
            "position": position,
            "bib": a.bib,
            "timestamp_ms": a.timestamp_ms,
            "confidence": a.confidence or 0.0,
            "status": a.status,
            "auto_position": a.auto_position,
            "manual_position": a.manual_position,
            "arrival_id": a.id,
            "time": _format_ms(a.timestamp_ms),
            "gap_to_winner": _format_ms(a.timestamp_ms - winner_ms),
            "gap_to_winner_ms": round(a.timestamp_ms - winner_ms, 3),
        }
        for position, a in enumerate(arrivals, start=1)
    ]


def _csv_text(value: str | None) -> str:
    """Keep spreadsheets from running a typed-in bib as a formula."""
    if value and value.lstrip()[:1] in ("=", "+", "-", "@"):
        return "'" + value
    return value or ""


def _attachment(race: Race, extension: str) -> dict[str, str]:
    """Content-Disposition with the race name, for any browser and any alphabet."""
    ascii_name = unicodedata.normalize("NFKD", race.name).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^A-Za-z0-9]+", "_", ascii_name).strip("_")[:80]
    plain = f"{slug}_{race.id}_results.{extension}".lstrip("_")
    pretty = re.sub(r'[\x00-\x1f\x7f/\\:*?"<>|]+', "_", race.name)[:80]
    pretty = f"{pretty}_{race.id}_results.{extension}"
    return {
        "Content-Disposition": f"attachment; filename=\"{plain}\"; filename*=UTF-8''{quote(pretty, safe='')}"
    }


@router.get("/export.csv")
def export_csv(race_id: str, db: Session = Depends(get_db)):
    race = get_race_or_404(db, race_id)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, _COLUMNS, extrasaction="ignore")
    writer.writeheader()
    for row in _results(db, race):
        writer.writerow({
            **row,
            "bib": _csv_text(row["bib"]),
            "timestamp_ms": f"{row['timestamp_ms']:.1f}",
            "confidence": f"{row['confidence']:.4f}",
        })
    return Response(buf.getvalue(), media_type="text/csv", headers=_attachment(race, "csv"))


@router.get("/export.json")
def export_json(race_id: str, response: Response, db: Session = Depends(get_db)):
    race = get_race_or_404(db, race_id)
    response.headers.update(_attachment(race, "json"))
    return {"race_id": race.id, "race_name": race.name, "results": _results(db, race)}
