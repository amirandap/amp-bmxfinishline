"""OCR bib extraction and confidence-weighted fusion."""

from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from app.config import OcrConfig
from app.core.types import Detection, Frame

logger = logging.getLogger(__name__)


# Longest side of a whole photo given to OCR, which then zooms in on it
_PHOTO_MAX_SIDE = 960


@dataclass
class OcrResult:
    bib: str | None
    confidence: float
    candidates: list[dict]  # [{bib: str, score: float}, ...]
    # True when more than one view backs the bib (or there was only one to read)
    corroborated: bool = False
    # True when another number is nearly as likely: a person has to look
    ambiguous: bool = False
    # The picture the bib was read from (unscaled), or the best view of the rider
    crop: np.ndarray | None = None
    # Set when every OCR call failed, as opposed to finding no number
    error: str | None = None


# ── OCR engine abstraction ──────────────────────────────────────────

class OcrUnavailableError(RuntimeError):
    """No OCR engine can be used on this machine."""


_ENGINES = ("easyocr", "paddleocr", "tesseract")


class _OcrEngine:
    """Thin wrapper around EasyOCR / PaddleOCR / Tesseract.

    Falls back to another installed engine when the requested one can't be loaded.
    The outcome is final: a failed start is not tried again for every frame.
    """

    def __init__(self, engine: str):
        if engine not in _ENGINES:
            raise ValueError(f"Unknown OCR engine: {engine}")
        self.requested = engine
        self.active: str | None = None
        self._engine: Any = None
        self._failure: str | None = None
        # One engine serves every race; none of them promises to be thread-safe
        self._lock = threading.Lock()

    def ensure_ready(self) -> str:
        """Load the engine; return the name of the one in use or raise OcrUnavailableError."""
        with self._lock:
            if self._failure is not None:
                raise OcrUnavailableError(self._failure)
            if self.active is None:
                self._load()
            return self.active

    def _load(self) -> None:
        problems = []
        for name in (self.requested, *(e for e in _ENGINES if e != self.requested)):
            try:
                self._engine = getattr(self, f"_load_{name}")()
            except ImportError:
                problems.append(f"{name}: not installed")
            except Exception as e:  # e.g. the model download failed
                problems.append(f"{name}: {e}")
            else:
                self.active = name
                if problems:
                    logger.warning("Using OCR engine %s instead (%s)", name, "; ".join(problems))
                return
        self._failure = (
            f"No OCR engine available ({'; '.join(problems)}). "
            "Install one of: easyocr, paddleocr, or pytesseract."
        )
        logger.error("%s", self._failure)
        raise OcrUnavailableError(self._failure)

    @staticmethod
    def _load_easyocr():
        import easyocr
        return easyocr.Reader(["en"], gpu=False, verbose=False)

    @staticmethod
    def _load_paddleocr():
        from paddleocr import PaddleOCR
        if hasattr(PaddleOCR, "predict"):  # 3.x: new arguments, new result format
            return PaddleOCR(
                lang="en",
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
            )
        return PaddleOCR(use_angle_cls=False, lang="en", show_log=False)

    @staticmethod
    def _load_tesseract():
        import pytesseract
        pytesseract.get_tesseract_version()  # raises when the program itself is missing
        return pytesseract

    def read(self, image: np.ndarray) -> list[tuple[str, float]]:
        """Return list of (text, confidence) from the image."""
        self.ensure_ready()
        with self._lock:
            return getattr(self, f"_read_{self.active}")(image)

    def _read_easyocr(self, image: np.ndarray) -> list[tuple[str, float]]:
        return [(text, float(conf)) for _, text, conf in self._engine.readtext(image)]

    def _read_paddleocr(self, image: np.ndarray) -> list[tuple[str, float]]:
        if hasattr(self._engine, "predict"):
            return [
                (text, float(conf))
                for page in self._engine.predict(image) or []
                for text, conf in zip(page["rec_texts"], page["rec_scores"])
            ]
        out = self._engine.ocr(image, cls=False)
        return [(line[1][0], float(line[1][1])) for line in (out[0] if out else None) or []]

    def _read_tesseract(self, image: np.ndarray) -> list[tuple[str, float]]:
        results: list[tuple[str, float]] = []
        # PSM 7 = single line; PSM 6 = single block
        for psm in (7, 6):
            data = self._engine.image_to_data(
                image,
                config=f"--oem 1 --psm {psm} -c tessedit_char_whitelist=0123456789",
                output_type=self._engine.Output.DICT,
            )
            for text, conf in zip(data["text"], data["conf"]):
                text = text.strip()
                if text and float(conf) > 0:
                    results.append((text, float(conf) / 100.0))
        return results


_ocr_engine: _OcrEngine | None = None
_ocr_engine_lock = threading.Lock()


def get_ocr_engine(engine: str = "easyocr") -> _OcrEngine:
    """The shared engine.  Loading is slow, so it is kept until another one is requested."""
    global _ocr_engine
    with _ocr_engine_lock:
        if _ocr_engine is None or _ocr_engine.requested != engine:
            _ocr_engine = _OcrEngine(engine)
        return _ocr_engine


# ── Where to look for the bib ───────────────────────────────────────

Box = tuple[float, float, float, float]


def _track_boxes(frames: list[Frame], track_id: int) -> dict[int, tuple[Box, int]]:
    """Where one track was in each frame: {frame index: (box, class_id)}.

    Frames in the middle where the tracker missed it are interpolated; frames before
    it appeared or after it was gone are left out.
    """
    seen: list[tuple[int, Box, int]] = []
    for f in frames:
        for d in f.detections or ():
            if d.track_id == track_id:
                seen.append((f.index, (d.x1, d.y1, d.x2, d.y2), d.class_id))
    boxes = {index: (box, cls) for index, box, cls in seen}
    for (i0, box0, cls), (i1, box1, _) in zip(seen, seen[1:]):
        for index in range(i0 + 1, i1):
            t = (index - i0) / (i1 - i0)
            boxes[index] = (tuple(a + t * (b - a) for a, b in zip(box0, box1)), cls)
    return boxes


def _bib_region(box: Box, class_id: int) -> Box:
    """Part of a detection box where the number is expected."""
    x1, y1, x2, y2 = box
    h = y2 - y1
    if class_id == 0:
        # Torso.  Full width: the box is tight and a cut-off digit is a wrong bib.
        return x1, y1 + 0.10 * h, x2, y1 + 0.70 * h
    # Bicycle without its rider: number plate at the top of the bike, torso above it
    return x1, y1 - 0.80 * h, x2, y1 + 0.50 * h


def _intersect(a: Box, b: Box) -> Box | None:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    return (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None


def _bib_regions(
    frames: list[Frame],
    detection: Detection,
    other_ids: tuple[int, ...],
    reading_zone: list[list[float]] | None,
) -> dict[int, tuple[Box, bool]]:
    """{frame index: (region to read, whether the rider is completely inside)}, following the rider.

    Frames without the rider are left out.
    """
    zone: Box | None = None
    if reading_zone and len(reading_zone) >= 3:
        xs, ys = [p[0] for p in reading_zone], [p[1] for p in reading_zone]
        zone = (min(xs), min(ys), max(xs), max(ys))

    tracks = [_track_boxes(frames, track_id) for track_id in (detection.track_id, *other_ids)]

    regions: dict[int, tuple[Box, bool]] = {}
    for f in frames:
        # Person before bicycle: the torso is known instead of guessed
        views = sorted((t[f.index] for t in tracks if f.index in t), key=lambda v: v[1])
        if not views:
            continue
        if zone is None:
            box = views[0][0]
            whole = box[0] > 2 and box[2] < f.image.shape[1] - 2
            regions[f.index] = (_bib_region(*views[0]), whole)
            continue
        boxes = [box for box, _ in views]
        rider: Box = (
            min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes),
        )
        inside = _intersect(rider, zone)
        if inside is not None:
            widest = min(rider[2] - rider[0], zone[2] - zone[0])
            regions[f.index] = (inside, inside[2] - inside[0] >= 0.95 * widest)

    if not regions:
        # Nothing known about the rider's path, or it never touched the zone
        box = (detection.x1, detection.y1, detection.x2, detection.y2)
        fallback = zone or _bib_region(box, detection.class_id)
        regions = {f.index: (fallback, True) for f in frames}
    return regions


def _crop(image: np.ndarray, region: Box) -> np.ndarray:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in region)
    return image[max(0, y1):max(0, min(h, y2)), max(0, x1):max(0, min(w, x2))]


_DIGIT_SUBS: dict[str, str] = {
    "S": "5", "s": "5",
    "O": "0", "o": "0",
    "I": "1", "l": "1",
    "Z": "2",
    "B": "8",
    "G": "6",
    "g": "9", "q": "9",
}


# The database column holds 8 characters
_LONGEST_SUGGESTION = 8


def _parse_bib(text: str, max_digits: int) -> tuple[str, bool] | None:
    """(number, certain) read from an OCR text, or None when there is no number in it.

    Certain means: the text shows exactly this number.  Everything that takes a guess is
    only a suggestion for a person to check: letters read as digits, a number in two
    parts, or one longer than any bib in the race.

    Only words that are mostly digits count: "4O" is 40, but the sponsor "BOSS" isn't
    8055, nor is "No 7" 07.  A letter in front is the rider's class: "B12" is 12.
    """
    numbers, certain = [], True
    for word in re.findall(r"[^\W_]+", text):
        plain = sum(c in "0123456789" for c in word)
        if not plain or 2 * plain < len(word):
            continue
        certain = certain and plain == len(word)
        if len(word) > 2 or word[0] not in "Il":  # a "1" more often than a class
            word = re.sub(r"^[^0-9]+(?=[0-9])", "", word)
        digits = "".join(_DIGIT_SUBS.get(c, c) for c in word)
        digits = re.sub(r"[^0-9]", "", digits)
        if len(digits) > max_digits:  # "123B": the letter isn't one more digit
            digits = re.sub(r"[^0-9]", "", word)
        if digits:
            numbers.append(digits)
    if not numbers:
        return None
    bib = "".join(numbers)
    if len(numbers) > 1:
        certain = False
        if len(bib) > max_digits:
            bib = max(numbers, key=len)
    return bib[:_LONGEST_SUGGESTION], certain and len(bib) <= max_digits


# ── Fusion: confidence-weighted voting ──────────────────────────────

# Share of the total score the winning bib needs for its confidence to count in full
_FULL_TRUST_SHARE = 0.6
# How far the runner-up has to be behind the winner, as a fraction of the winner's score
_CLEAR_MARGIN = 0.4
# A longer number wins over a part of itself from this fraction of the part's score
_LONGER_WINS_AT = 0.5


def fuse_readings(readings: list[tuple[str, float]], top_n: int = 3) -> OcrResult:
    """Fuse multiple OCR readings into a final bib via weighted voting.

    *readings* is [(bib_string, confidence), ...].  The confidence is the winner's
    average, lowered when other readings compete with it.

    A plate that is partly hidden or cut off by the crop reads as a part of its
    number, so "8" next to repeated "88" is probably an 88: the longer number wins
    when it has solid support of its own, and otherwise makes the short one doubtful.
    A single long reading does neither.
    """
    if not readings:
        return OcrResult(bib=None, confidence=0.0, candidates=[])

    scores: dict[str, float] = {}
    counts: dict[str, int] = {}
    for bib, conf in readings:
        scores[bib] = scores.get(bib, 0.0) + conf
        counts[bib] = counts.get(bib, 0) + 1

    ranked = sorted(scores, key=scores.get, reverse=True)
    candidates = [{"bib": b, "score": round(scores[b], 4)} for b in ranked[:top_n]]

    def repeated_longer(short: str) -> list[str]:
        return [b for b in ranked if short in b and b != short and counts[b] >= 2]

    best = ranked[0]
    while longer := [b for b in repeated_longer(best) if scores[b] >= _LONGER_WINS_AT * scores[best]]:
        best = longer[0]

    score = scores[best]
    if score <= 0:
        return OcrResult(bib=best, confidence=0.0, candidates=candidates, ambiguous=True)
    # A part of the winner contradicts it only half as much as a different number does,
    # and a longer number that contains it twice as much
    against = sum(scores[b] * (0.5 if b in best else 1.0) for b in ranked if b != best)
    doubted_by = repeated_longer(best)
    rival = max((scores[b] * (2.0 if b in doubted_by else 1.0) for b in ranked if b != best), default=0.0)
    margin = max(0.0, 1.0 - rival / score)

    confidence = score / counts[best]
    confidence *= min(1.0, score / (score + against) / _FULL_TRUST_SHARE)
    confidence *= 0.5 + 0.5 * min(1.0, margin / _CLEAR_MARGIN)

    return OcrResult(
        bib=best,
        confidence=round(confidence, 4),
        candidates=candidates,
        corroborated=counts[best] >= 2,
        ambiguous=margin < _CLEAR_MARGIN,
    )


def _with_suggestions(result: OcrResult, guesses: list[tuple[str, float]], top_n: int = 3) -> OcrResult:
    """Add uncertain readings to a fused result.  They can raise doubt, never confidence."""
    if not guesses:
        return result
    if result.bib is None:
        result = fuse_readings(guesses, top_n)
        result.corroborated = False
        return result

    scores: dict[str, float] = {}
    counts: dict[str, int] = {}
    for bib, conf in guesses:
        scores[bib] = scores.get(bib, 0.0) + conf
        counts[bib] = counts.get(bib, 0) + 1
    own = next((c["score"] for c in result.candidates if c["bib"] == result.bib), 0.0)
    for bib, score in scores.items():
        if bib in result.bib:
            continue
        # A longer number that keeps coming back: "123" is probably a part of it
        weight = 2.0 if result.bib in bib and counts[bib] >= 2 else 1.0
        if weight * score > (1.0 - _CLEAR_MARGIN) * own:
            result.ambiguous = True
    likeliest = max(scores, key=scores.get)
    if result.ambiguous and scores[likeliest] > own:
        result.bib = likeliest

    totals = {c["bib"]: c["score"] for c in result.candidates}
    for bib, score in scores.items():
        totals[bib] = round(totals.get(bib, 0.0) + score, 4)
    ranked = sorted(totals, key=lambda b: (b == result.bib, totals[b]), reverse=True)
    result.candidates = [{"bib": b, "score": totals[b]} for b in ranked[:top_n]]
    if result.ambiguous:
        result.confidence = round(result.confidence * 0.5, 4)
    return result


# ── Main entry point ────────────────────────────────────────────────

# Frames that have to read the same number before the rest is skipped and the number is
# trusted.  A plate half covered by another rider can read as "1" for 17 in a few frames.
_AGREEING_FRAMES = 3


@dataclass
class BibViews:
    """The parts of a burst that OCR needs, in reading order.  Holds no whole frames."""
    crops: list[tuple[int, np.ndarray]]  # (frame index, picture)
    crossing_frame_index: int | None = None

    @property
    def nbytes(self) -> int:
        return sum(image.nbytes for _, image in self.crops)

    def thinned(self, keep: int) -> BibViews:
        """The first *keep* views, which are the most promising and already spread out."""
        return BibViews(self.crops[:keep], self.crossing_frame_index)


def _spread(frames: list[Frame]) -> list[Frame]:
    """Same frames, in an order that covers the whole range early."""
    step = max(1, len(frames) // 5)
    return [f for offset in range(step) for f in frames[offset::step]]


def bib_views(
    burst_frames: list[Frame],
    detection: Detection,
    reading_zone: list[list[float]] | None = None,
    crossing_frame_index: int | None = None,
    other_ids: tuple[int, ...] = (),
) -> BibViews:
    """Cut out where the rider's number is expected in each frame of a burst.

    Each frame is cropped to where the rider was in *that* frame (a rider moves
    several metres during a burst), using the boxes in ``Frame.detections`` of the
    crossing track and of *other_ids*, the same rider's other tracks (person ↔ bicycle,
    ids from before the tracker lost them).  Frames without the rider are skipped.

    Frames are in approach-first order (pre-crossing frames before post-crossing
    frames) because the rider's bib faces the camera during approach but is hidden
    after passing.  Frames that show only part of the rider come last, and the rest are
    sampled across the whole burst: neighbouring frames make the same mistake.
    """
    regions = _bib_regions(burst_frames, detection, other_ids, reading_zone)
    groups: dict[tuple[bool, bool], list[Frame]] = {}
    for f in burst_frames:
        if f.index in regions:
            after = crossing_frame_index is not None and f.index > crossing_frame_index
            groups.setdefault((not regions[f.index][1], after), []).append(f)
    crops = []
    for f in (f for key in sorted(groups) for f in _spread(groups[key])):
        crop = _crop(f.image, regions[f.index][0])
        if crop.size:
            crops.append((f.index, crop.copy()))  # a view would keep the whole frame alive
    return BibViews(crops, crossing_frame_index)


def photo_views(frames: list[Frame]) -> BibViews:
    """Candidates that are photos of one participant: the number may be anywhere on them."""
    crops = []
    for f in frames:
        scale = min(1.0, _PHOTO_MAX_SIDE / max(f.image.shape[:2]))
        image = f.image if scale == 1.0 else cv2.resize(
            f.image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA,
        )
        crops.append((f.index, image.copy()))
    return BibViews(crops)


def read_bib(
    views: BibViews,
    cfg: OcrConfig,
    should_stop: Callable[[], bool] = lambda: False,
) -> OcrResult:
    """Run OCR on a rider's views at multiple scales and return the fused bib result.

    Reading stops early once several frames agree clearly with enough confidence, after
    ``cfg.max_seconds_per_rider``, or when *should_stop* returns True.  Each view is
    processed at ``cfg.zoom_scale`` *and* every scale in ``cfg.extra_scales``.
    Raises OcrUnavailableError when there is no engine.
    """
    engine = get_ocr_engine(cfg.engine)
    engine.ensure_ready()
    deadline = time.monotonic() + cfg.max_seconds_per_rider

    scales = sorted({s for s in (cfg.zoom_scale, *cfg.extra_scales) if s > 0}) or [1.0]
    readings: list[tuple[str, float]] = []
    guesses: list[tuple[str, float]] = []
    # Best view of each bib: bib → (confidence, crop), and the frames it was read in
    best_view: dict[str, tuple[float, np.ndarray]] = {}
    seen_in: dict[str, set[int]] = {}
    calls = failures = 0
    last_error: Exception | None = None
    interrupted = False

    for index, crop in views.crops:
        for scale in scales:
            interrupted = should_stop() or time.monotonic() > deadline
            if interrupted:
                break
            scaled = crop
            if scale != 1.0:
                size = (max(1, int(crop.shape[1] * scale)), max(1, int(crop.shape[0] * scale)))
                scaled = cv2.resize(crop, size, interpolation=cv2.INTER_CUBIC)
            calls += 1
            try:
                texts = engine.read(scaled)
            except Exception as e:
                failures += 1
                last_error = e
                if failures == 1:
                    logger.warning("OCR error frame=%d scale=%.1f: %s", index, scale, e)
                continue
            for text, conf in texts:
                parsed = _parse_bib(text, cfg.max_digits)
                if parsed is None:
                    continue
                bib, certain = parsed
                (readings if certain else guesses).append((bib, conf))
                if certain:
                    seen_in.setdefault(bib, set()).add(index)
                if bib not in best_view or conf > best_view[bib][0]:
                    best_view[bib] = (conf, crop)

        if interrupted:
            break
        if readings:
            interim = _with_suggestions(fuse_readings(readings), guesses)
            if (
                interim.confidence >= cfg.confidence_threshold
                and not interim.ambiguous
                and len(seen_in[interim.bib]) >= _AGREEING_FRAMES
            ):
                break

    result = _with_suggestions(fuse_readings(readings), guesses)
    if result.bib is not None:
        # Fewer views are enough only if there were no others, not if those weren't read
        needed = _AGREEING_FRAMES if interrupted else min(_AGREEING_FRAMES, len(views.crops))
        result.corroborated = len(seen_in.get(result.bib, ())) >= needed
        result.crop = best_view[result.bib][1]
    elif views.crops:
        # No number found: keep the rider's view nearest to the line for a person to read
        target = views.crossing_frame_index
        if target is None:
            target = max(index for index, _ in views.crops)
        result.crop = min(views.crops, key=lambda view: abs(view[0] - target))[1]
    if calls and failures == calls:
        result.error = str(last_error)
    logger.info(
        "OCR result  bib=%s  conf=%.3f  readings=%d+%d  calls=%d  failures=%d  interrupted=%s  candidates=%s",
        result.bib, result.confidence, len(readings), len(guesses), calls, failures, interrupted,
        result.candidates,
    )
    return result


def extract_bib(
    burst_frames: list[Frame],
    detection: Detection,
    cfg: OcrConfig,
    reading_zone: list[list[float]] | None = None,
    crossing_frame_index: int | None = None,
    partner_id: int | None = None,
    should_stop: Callable[[], bool] = lambda: False,
) -> OcrResult:
    """``bib_views`` and ``read_bib`` in one go."""
    other_ids = () if partner_id is None else (partner_id,)
    return read_bib(
        bib_views(burst_frames, detection, reading_zone, crossing_frame_index, other_ids),
        cfg, should_stop,
    )
