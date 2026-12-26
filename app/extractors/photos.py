"""Candidate photos that already exist: one picture per participant, ordered by capture time."""

from __future__ import annotations

import datetime
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
from PIL import Image

from app.core.types import Candidate, Frame

PHOTO_EXTENSIONS = (".jpg", ".jpeg", ".png")
_EXIF_IFD = 0x8769
_TAKEN = 36867  # DateTimeOriginal
_SUBSEC = 37521  # SubSecTimeOriginal
# Stand-in spacing for photos without a capture time: keeps their order, nothing more
_UNTIMED_STEP_MS = 1000.0


def _natural(path: Path) -> list:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.name)]


def _taken_ms(path: Path) -> float | None:
    try:
        with Image.open(path) as image:
            exif = image.getexif().get_ifd(_EXIF_IFD)
        taken = datetime.datetime.strptime(str(exif[_TAKEN]), "%Y:%m:%d %H:%M:%S")
    except (OSError, KeyError, ValueError):
        return None
    fraction = str(exif.get(_SUBSEC, "")).strip("\x00 ")
    seconds = float(f"0.{fraction}") if fraction.isdigit() else 0.0
    return ((taken - datetime.datetime(1970, 1, 1)).total_seconds() + seconds) * 1000


@dataclass(frozen=True)
class PhotoBatch:
    paths: list[Path]  # in finishing order
    times_ms: list[float]  # from the first photo
    untimed: int  # photos without a capture time

    @property
    def total(self) -> int:
        return len(self.paths)

    def candidates(self) -> Iterator[tuple[Candidate, list[Frame]]]:
        """One candidate per photo, decoded only when it is its turn."""
        for i, (path, ms) in enumerate(zip(self.paths, self.times_ms)):
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)  # applies the EXIF rotation
            if image is None:
                raise RuntimeError(f"Could not read the photo {path.name}")
            candidate = Candidate(
                track_id=i + 1, timestamp_ms=ms, frame_index=i, detection=None,
                observed=not self.untimed,
            )
            yield candidate, [Frame(image=image, timestamp_ms=ms, index=i)]


def load_candidates(folder: str | Path) -> PhotoBatch:
    """The photos in *folder*.  Capture times are used only when every photo has one."""
    paths = sorted(
        (p for p in Path(folder).iterdir() if p.suffix.lower() in PHOTO_EXTENSIONS), key=_natural,
    )
    if not paths:
        raise RuntimeError("There are no photos to process")
    taken = [_taken_ms(p) for p in paths]
    untimed = sum(ms is None for ms in taken)
    if untimed:
        return PhotoBatch(paths, [i * _UNTIMED_STEP_MS for i in range(len(paths))], untimed)
    ordered = sorted(zip(taken, paths), key=lambda pair: pair[0])
    first = ordered[0][0]
    return PhotoBatch([p for _, p in ordered], [round(ms - first, 3) for ms, _ in ordered], 0)
