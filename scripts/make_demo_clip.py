"""Make a short synthetic race clip, so you can try the app without filming one.

    python scripts/make_demo_clip.py                 # writes data/demo_race.mp4

Four numbered riders on bicycles cross a painted finish line, two of them 150 ms apart.
They are drawn by this script, so the clip has no third-party pictures in it.

Prints the true finish order and a calibration to send to POST /races/{id}/calibration.
"""

from __future__ import annotations

import argparse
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
PEDAL_TURNS_S = 1.4
LINE_X = 700
TRACK_TOP = 330

Color = tuple[int, int, int]


# Colours are B, G, R
@dataclass(frozen=True)
class Rider:
    bib: str
    cross_s: float  # when the middle of the rider reaches the line
    ground_y: int
    height: int
    jersey: Color
    shorts: Color
    helmet: Color
    skin: Color
    bike: Color


# Far lane first: riders are painted in this order, so nearer ones cover farther ones.
RIDERS = [
    Rider("47", 2.70, 540, 250, (190, 110, 30), (35, 35, 35), (40, 40, 40), (80, 115, 165), (40, 40, 190)),
    Rider("12", 1.40, 580, 265, (40, 40, 200), (40, 40, 40), (245, 245, 245), (120, 160, 215), (180, 90, 20)),
    Rider("88", 4.10, 610, 275, (30, 190, 235), (90, 60, 40), (200, 120, 40), (60, 85, 125), (220, 220, 220)),
    Rider("305", 2.85, 690, 300, (60, 170, 60), (50, 40, 30), (40, 60, 220), (140, 180, 230), (30, 30, 30)),
]

# Riders are drawn on a CANVAS x CANVAS grid, this many times larger and then scaled down
CANVAS, SMOOTH = 440, 4
REAR, FRONT, CRANK = (105, 350), (330, 350), (205, 352)  # wheel hubs and pedal axle
SEAT, STEM = (178, 248), (298, 240)
HIP, SHOULDER = (180, 232), (256, 142)
WHEEL_RADIUS, PEDAL_RADIUS = 68, 22
# Left, top, right, bottom of the drawing
SPRITE = (27, 52, 408, 424)
PLATE_CENTER, PLATE_SIZE = (222, 188), (72, 46)


def shade(color: Color, factor: float) -> Color:
    return tuple(int(c * factor) for c in color)


class Pen:
    """Draws on a picture and marks the same pixels as opaque."""

    def __init__(self) -> None:
        self.image = np.full((CANVAS * SMOOTH, CANVAS * SMOOTH, 3), 128, np.uint8)
        self.alpha = np.zeros(self.image.shape[:2], np.uint8)

    def _both(self, draw, color: Color) -> None:
        draw(self.image, color)
        draw(self.alpha, 255)

    @staticmethod
    def _point(p) -> tuple[int, int]:
        return round(p[0] * SMOOTH), round(p[1] * SMOOTH)

    def line(self, p, q, width: float, color: Color) -> None:
        a, b, w = self._point(p), self._point(q), round(width * SMOOTH)
        self._both(lambda target, c: cv2.line(target, a, b, c, w, cv2.LINE_AA), color)

    def circle(self, center, radius: float, color: Color, width: float = 0) -> None:
        c, r, w = self._point(center), round(radius * SMOOTH), round(width * SMOOTH) or -1
        self._both(lambda target, col: cv2.circle(target, c, r, col, w, cv2.LINE_AA), color)

    def oval(self, center, axes, angle: float, color: Color, start: float = 0, end: float = 360) -> None:
        c, a = self._point(center), self._point(axes)
        self._both(lambda target, col: cv2.ellipse(target, c, a, angle, start, end, col, -1, cv2.LINE_AA), color)

    def limb(self, p, q, start_radius: float, end_radius: float, color: Color) -> None:
        """A rounded, tapering shape from p to q, darker along one side."""
        p, q = np.array(p, float), np.array(q, float)
        along = q - p
        across = np.array([-along[1], along[0]]) / np.hypot(*along)
        corners = np.array([
            p + across * start_radius, q + across * end_radius,
            q - across * end_radius, p - across * start_radius,
        ])
        outline = np.round(corners * SMOOTH).astype(int)
        self._both(lambda target, c: cv2.fillConvexPoly(target, outline, c, cv2.LINE_AA), color)
        self.circle(p, start_radius, color)
        self.circle(q, end_radius, color)
        self.line(
            p - across * start_radius * 0.55, q - across * end_radius * 0.55,
            min(start_radius, end_radius) * 0.7, shade(color, 0.72),
        )


def knee(hip, foot, thigh: float = 78, shin: float = 80) -> np.ndarray:
    """Where the knee is when hip and foot are given: bent forwards."""
    hip, foot = np.array(hip, float), np.array(foot, float)
    reach = foot - hip
    distance = np.hypot(*reach)
    along = (thigh ** 2 - shin ** 2 + distance ** 2) / (2 * distance)
    bend = np.sqrt(max(0.0, thigh ** 2 - along ** 2))
    return hip + (reach * along + np.array([reach[1], -reach[0]]) * bend) / distance


def draw_bicycle(pen: Pen, rider: Rider) -> None:
    for hub in (REAR, FRONT):
        for angle in np.arange(0, np.pi, np.pi / 8):
            spoke = np.array([np.cos(angle), np.sin(angle)]) * (WHEEL_RADIUS - 2)
            pen.line(hub - spoke, hub + spoke, 0.8, (150, 150, 150))
        pen.circle(hub, WHEEL_RADIUS, (28, 28, 28), 9)
        pen.circle(hub, WHEEL_RADIUS - 6, (190, 190, 190), 2)
        pen.circle(hub, 7, (70, 70, 70))
    tubes = [(CRANK, SEAT), (CRANK, STEM), (SEAT, STEM), (REAR, CRANK), (REAR, SEAT), (STEM, FRONT)]
    for start, end in tubes:
        pen.line(start, end, 7, rider.bike)
    pen.line((294, 222), STEM, 6, (60, 60, 60))
    pen.line((294, 222), (316, 218), 6, (30, 30, 30))
    pen.line((160, 244), (196, 244), 9, (25, 25, 25))
    pen.circle(CRANK, 17, (90, 90, 90), 3)


def draw_leg(pen: Pen, rider: Rider, foot: np.ndarray, light: float) -> None:
    joint = knee(HIP, foot)
    pen.limb(HIP, joint, 22, 15, shade(rider.shorts, light))
    pen.limb(joint * 0.75 + np.array(HIP) * 0.25, joint, 16, 14, shade(rider.skin, light))
    pen.limb(joint, foot, 13, 8, shade(rider.skin, light))
    pen.limb(foot, foot + [22, 3], 8, 6, shade((235, 235, 235), light))


def draw_arm(pen: Pen, rider: Rider, elbow, hand, light: float) -> None:
    pen.limb(SHOULDER, elbow, 15, 11, shade(rider.jersey, light))
    pen.limb(elbow, hand, 10, 7, shade(rider.skin, light))


def draw_rider(rider: Rider, pedal_angle: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (image, alpha 0..1), cropped and scaled to the rider's height."""
    pen = Pen()
    pedal = PEDAL_RADIUS * np.array([np.cos(pedal_angle), np.sin(pedal_angle)])
    draw_leg(pen, rider, np.array(CRANK) - pedal, 0.6)
    draw_arm(pen, rider, (268, 196), (306, 222), 0.62)
    draw_bicycle(pen, rider)
    pen.line(CRANK, np.array(CRANK) + pedal, 5, (60, 60, 60))
    pen.limb(HIP, SHOULDER, 27, 30, rider.jersey)
    draw_leg(pen, rider, np.array(CRANK) + pedal, 1.0)
    draw_arm(pen, rider, (274, 200), (312, 218), 1.0)
    pen.circle((314, 217), 8, (40, 40, 40))

    pen.limb((262, 126), (272, 104), 12, 12, rider.skin)
    pen.oval((284, 92), (20, 25), -10, rider.skin)
    pen.oval((300, 92), (3, 4), 0, (30, 30, 30))
    pen.oval((280, 82), (31, 25), -14, rider.helmet, 170, 365)
    for x in (260, 272, 284):
        pen.line((x, 62), (x - 10, 80), 4, shade(rider.helmet, 0.5))
    pen.line((270, 92), (276, 116), 2, (40, 40, 40))
    draw_plate(pen, rider.bib)

    left, top, right, bottom = SPRITE
    part = np.s_[top * SMOOTH:bottom * SMOOTH, left * SMOOTH:right * SMOOTH]
    size = (round((right - left) * rider.height / (bottom - top)), rider.height)
    image = cv2.resize(pen.image[part], size, interpolation=cv2.INTER_AREA)
    alpha = cv2.resize(pen.alpha[part], size, interpolation=cv2.INTER_AREA)
    return image, alpha.astype(np.float32) / 255


def draw_plate(pen: Pen, bib: str) -> None:
    """The number, in the middle of the rider, where OCR looks for it without a reading zone."""
    (x, y), (w, h) = PLATE_CENTER, PLATE_SIZE
    corners = [(round((x + sx * w / 2) * SMOOTH), round((y + sy * h / 2) * SMOOTH)) for sx, sy in ((-1, -1), (1, 1))]
    cv2.rectangle(pen.image, *corners, (250, 250, 250), -1)
    cv2.rectangle(pen.image, *corners, (30, 30, 30), SMOOTH)
    cv2.rectangle(pen.alpha, *corners, 255, -1)
    font, thickness = cv2.FONT_HERSHEY_SIMPLEX, 5 * SMOOTH
    (text_w, text_h), _ = cv2.getTextSize(bib, font, 1.0, 1)
    scale = min(w * 0.8 / text_w, h * 0.62 / text_h) * SMOOTH
    (text_w, text_h), _ = cv2.getTextSize(bib, font, scale, thickness)
    origin = (round(x * SMOOTH - text_w / 2), round(y * SMOOTH + text_h / 2))
    cv2.putText(pen.image, bib, origin, font, scale, (10, 10, 10), thickness, cv2.LINE_AA)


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
    background = make_background()
    for i in range(round(DURATION_S * FPS)):
        t = i / FPS
        frame = background.copy()
        for rider in RIDERS:
            left = LINE_X + (t - rider.cross_s) * SPEED_PX_S - rider.height * 0.565
            if not -rider.height * 1.1 < left < WIDTH:
                continue
            image, alpha = draw_rider(rider, 2 * np.pi * PEDAL_TURNS_S * (t + rider.cross_s))
            middle = (round(left + image.shape[1] / 2), rider.ground_y - 3)
            cv2.ellipse(frame, middle, (image.shape[1] // 2, 8), 0, 0, 360, (80, 92, 105), -1)
            paste(frame, image, alpha, round(left), rider.ground_y - rider.height)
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
