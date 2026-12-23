"""Make a short synthetic race clip, so you can try the app without filming one.

    python scripts/make_demo_clip.py                 # writes data/demo_race.mp4

Four numbered "riders" cross a painted finish line, two of them 150 ms apart. They are
people cut out of the sample photo that ships inside the ultralytics package (read from
your install, never copied into this repo), because YOLO does not detect drawn figures.

Prints the true finish order and a calibration to send to POST /races/{id}/calibration.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

WIDTH, HEIGHT, FPS = 1280, 720, 30
DURATION_S = 5.5
SPEED_PX_S = 640.0
LINE_X = 700
TRACK_TOP = 330

# Boxes [x1, y1, x2, y2] of the two people in ultralytics' bus.jpg who are fully visible.
PHOTO_SIZE = (1080, 810)
PEOPLE = {"cream": (49, 399, 245, 903), "black": (222, 402, 345, 860)}


@dataclass(frozen=True)
class Rider:
    bib: str
    person: str
    cross_s: float  # when the middle of the feet reaches the line
    feet_y: int
    height: int
    mirror: bool = False


# Far lane first: riders are painted in this order, so nearer ones cover farther ones.
RIDERS = [
    Rider("47", "black", 2.70, 560, 330),
    Rider("12", "cream", 1.40, 600, 350),
    Rider("88", "black", 4.10, 610, 360, mirror=True),
    Rider("305", "cream", 2.85, 670, 390, mirror=True),
]


def load_photo() -> np.ndarray:
    # find_spec locates the package without importing it (that would load torch)
    spec = importlib.util.find_spec("ultralytics")
    if spec is None or not spec.submodule_search_locations:
        sys.exit("ultralytics is not installed. Run `make setup` or `pip install -r requirements.txt`.")
    path = Path(next(iter(spec.submodule_search_locations))) / "assets" / "bus.jpg"
    photo = cv2.imread(str(path))
    if photo is None or photo.shape[:2] != PHOTO_SIZE:
        sys.exit(f"The sample photo is missing or has changed: {path}")
    return photo


def cut_out(photo: np.ndarray, box: tuple[int, int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Return (image, alpha 0..1) of the person in *box*, without the background."""
    x1, y1, x2, y2 = box
    mask = np.zeros(photo.shape[:2], np.uint8)
    background, foreground = np.zeros((1, 65)), np.zeros((1, 65))
    cv2.setRNGSeed(0)
    cv2.grabCut(photo, mask, (x1, y1, x2 - x1, y2 - y1), background, foreground, 6, cv2.GC_INIT_WITH_RECT)
    alpha = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.float32)
    alpha = cv2.GaussianBlur(alpha, (3, 3), 0)
    return photo[y1:y2, x1:x2].copy(), alpha[y1:y2, x1:x2]


def make_sprite(rider: Rider, cutouts: dict[str, tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    image, alpha = cutouts[rider.person]
    if rider.mirror:
        image, alpha = image[:, ::-1], alpha[:, ::-1]
    scale = rider.height / image.shape[0]
    size = (round(image.shape[1] * scale), rider.height)
    image = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)
    alpha = cv2.resize(alpha, size, interpolation=cv2.INTER_LINEAR)

    # Number plate on the chest. Without a reading zone, OCR sees only the middle half of the
    # box, so the plate has to be narrower than that.
    w, h = size
    plate_w, plate_h = round(w * 0.42), round(h * 0.13)
    x, y = (w - plate_w) // 2, round(h * 0.25)
    cv2.rectangle(image, (x, y), (x + plate_w, y + plate_h), (250, 250, 250), -1)
    cv2.rectangle(image, (x, y), (x + plate_w, y + plate_h), (30, 30, 30), 1)
    alpha[y:y + plate_h + 1, x:x + plate_w + 1] = 1.0
    font, thickness = cv2.FONT_HERSHEY_SIMPLEX, max(2, round(h / 110))
    (text_w, text_h), _ = cv2.getTextSize(rider.bib, font, 1.0, thickness)
    font_scale = min(plate_w * 0.84 / text_w, plate_h * 0.68 / text_h)
    (text_w, text_h), _ = cv2.getTextSize(rider.bib, font, font_scale, thickness)
    origin = (x + (plate_w - text_w) // 2, y + (plate_h + text_h) // 2)
    cv2.putText(image, rider.bib, origin, font, font_scale, (10, 10, 10), thickness, cv2.LINE_AA)
    return image, alpha


def make_background() -> np.ndarray:
    rng = np.random.default_rng(7)
    scene = np.zeros((HEIGHT, WIDTH, 3), np.float32)
    sky = np.linspace(0, 1, TRACK_TOP - 60)[:, None, None]
    scene[:TRACK_TOP - 60] = np.array([225, 190, 150]) * (1 - sky) + np.array([240, 228, 215]) * sky
    scene[TRACK_TOP - 60:TRACK_TOP] = (70, 125, 80)
    scene[TRACK_TOP:] = (112, 128, 146)
    noise = cv2.GaussianBlur(rng.normal(0, 26, (HEIGHT, WIDTH, 1)).astype(np.float32), (5, 5), 0)
    scene[TRACK_TOP - 60:] += noise[TRACK_TOP - 60:, :, None]
    cv2.rectangle(scene, (LINE_X - 9, TRACK_TOP), (LINE_X + 9, HEIGHT), (245, 245, 245), -1)
    return np.clip(scene, 0, 255).astype(np.uint8)


def paste(frame: np.ndarray, image: np.ndarray, alpha: np.ndarray, left: int, top: int) -> None:
    h, w = image.shape[:2]
    x1, x2 = max(0, left), min(WIDTH, left + w)
    y1, y2 = max(0, top), min(HEIGHT, top + h)
    if x1 >= x2 or y1 >= y2:
        return
    part = np.s_[y1 - top:y2 - top, x1 - left:x2 - left]
    a = alpha[part][:, :, None]
    frame[y1:y2, x1:x2] = (image[part] * a + frame[y1:y2, x1:x2] * (1 - a)).astype(np.uint8)


def render_frames():
    photo = load_photo()
    cutouts = {name: cut_out(photo, box) for name, box in PEOPLE.items()}
    sprites = [(rider, *make_sprite(rider, cutouts)) for rider in RIDERS]
    background = make_background()
    for i in range(round(DURATION_S * FPS)):
        t = i / FPS
        frame = background.copy()
        for rider, image, alpha in sprites:
            center_x = LINE_X + (t - rider.cross_s) * SPEED_PX_S
            bob = round(2 * np.sin(t * 12 + rider.cross_s))
            cv2.ellipse(frame, (round(center_x), rider.feet_y - 4), (image.shape[1] // 2, 9),
                        0, 0, 360, (80, 92, 105), -1)
            paste(frame, image, alpha, round(center_x - image.shape[1] / 2), rider.feet_y - image.shape[0] + bob)
        yield frame


def write_video(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if ffmpeg := shutil.which("ffmpeg"):
        # H.264, so that the browser can play it too
        command = [
            ffmpeg, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-",
            "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
            for frame in render_frames():
                process.stdin.write(frame.tobytes())
            process.stdin.close()
            if process.wait() != 0:
                sys.exit("ffmpeg failed")
        return
    print("ffmpeg not found: the clip will process fine, but browsers may not play it.", file=sys.stderr)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    if not writer.isOpened():
        sys.exit(f"Cannot write {path}")
    for frame in render_frames():
        writer.write(frame)
    writer.release()


def calibration() -> dict:
    return {
        "roi_polygon": [[0, TRACK_TOP - 120], [WIDTH, TRACK_TOP - 120], [WIDTH, HEIGHT], [0, HEIGHT]],
        "finish_line": [[LINE_X, TRACK_TOP], [LINE_X, HEIGHT - 1]],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-o", "--output", type=Path, default=Path("data/demo_race.mp4"))
    args = parser.parse_args()

    write_video(args.output)
    order = sorted(RIDERS, key=lambda r: r.cross_s)
    print(f"Wrote {args.output}  ({WIDTH}x{HEIGHT}, {DURATION_S:g} s at {FPS} fps)")
    print("Finish order:", ", ".join(f"{r.bib} at {r.cross_s:.2f} s" for r in order))
    print("Calibration:")
    print(json.dumps(calibration()))


if __name__ == "__main__":
    main()
