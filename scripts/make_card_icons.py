"""Draw the icons Nota's LINE cards show (r104; animated in r105).

The glyphs are the 24-unit stroke icons of the card design canvas
(2026-09-29). LINE Flex cards can only show images, so each glyph becomes a
PNG: drawn four times larger than the output and scaled down for smooth
edges, on a transparent background so the card's own tile colour shows
through.

    <name>.png             white glyph, for the card's translucent icon tile
    <name>-light.png       white glyph as well (older names)
    <name>-muted.png       white at 72%, for small hints on any card colour
    <name>-alert.png       soft red, for the red-washed trash tile (刪除)
    <name>-anim.png        the tile glyph as an APNG that plays its motion once
    <name>-light-anim.png  the same in white (the outlined 查不到 tile)
    <name>-alert-anim.png  the trash glyph's motion in soft red
    <name>-ink.png         dark ink, for the gold 記帳 card (r136)
    <name>-ink-anim.png    the 記帳 glyphs' motion in dark ink

r125: the cards' look v4 (deep jewel colours) puts every tile glyph in white
on a translucent tile, so one glyph serves every card colour.

Each animation is the canvas's CSS motion frame by frame (0.35 s rest, then
about a second of movement) and ends on the finished glyph. The APNG's
default image is the finished glyph too, so a client that does not play
animations still shows the whole icon.

usage: python scripts/make_card_icons.py [OUTPUT_DIR]
"""

from __future__ import annotations

import math
import re
import sys
from collections.abc import Callable
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw

# (red, green, blue, opacity) of each variant.
COLOURS = {
    "": (0xFF, 0xFF, 0xFF, 1.0),
    "-light": (0xFF, 0xFF, 0xFF, 1.0),
    "-muted": (0xFF, 0xFF, 0xFF, 0.72),
}
# Variants only some glyphs have.
EXTRA_COLOURS = {"trash": {"-alert": (0xFF, 0x9A, 0x9E, 1.0)}}
# r136: the 記帳 glyphs are drawn only in the gold card's dark ink.
INK = (0x1C, 0x1A, 0x14, 1.0)
LEDGER_ICONS = ("receipt", "wallet", "scan", "gauge", "pie", "list", "tag", "book")
ONLY_COLOURS = {name: {"-ink": INK} for name in LEDGER_ICONS}
VIEWBOX = 24
OUTPUT_SIZE = 96
SUPERSAMPLE = 4
STROKE_WIDTH = 2.2
FRAME_MS = 40

ICONS: dict[str, list[str]] = {
    "note": [
        "M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z",
        "M14 3v5h5",
        "M9 13h6",
        "M9 17h4",
    ],
    "link": [
        "M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71",
        "M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71",
    ],
    "photo": ["rect 3 3 18 18 2", "circle 8.5 8.5 1.5", "M21 15l-5-5L5 21"],
    "file": [
        "M21.44 11.05l-9.19 9.19a6 6 0 0 1-8.49-8.49l9.19-9.19"
        "a4 4 0 0 1 5.66 5.66l-9.2 9.19a2 2 0 0 1-2.83-2.83l8.49-8.48",
    ],
    "summary": ["M4 6h16", "M4 10h16", "M4 14h10", "M4 18h7"],
    "bell": ["M18 8a6 6 0 0 0-12 0c0 7-3 9-3 9h18s-3-2-3-9", "M13.73 21a2 2 0 0 1-3.46 0"],
    "alarm": ["circle 12 13 8", "M12 9v4l2.5 2.5", "M5 3L2 6", "M22 6l-3-3"],
    "search": ["circle 11 11 7", "M21 21l-4.35-4.35"],
    "photos": ["rect 7 7 14 14 2", "M3 17V5a2 2 0 0 1 2-2h12", "M21 16l-4-4-7 7"],
    "trash": [
        "M3 6h18",
        "M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2",
        "M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6",
        "M10 11v6",
        "M14 11v6",
    ],
    "searchx": ["circle 11 11 7", "M21 21l-4.35-4.35", "M8.5 8.5l5 5", "M13.5 8.5l-5 5"],
    "open": [
        "M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6",
        "M15 3h6v6",
        "M10 14L21 3",
    ],
    "copy": ["rect 9 9 12 12 2", "M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"],
    "chevron": ["M9 6l6 6-6 6"],
    "expand": ["M15 3h6v6", "M9 21H3v-6", "M21 3l-7 7", "M3 21l7-7"],
    # r136: 記帳, the glyphs of the canvas 「…」.
    "receipt": [
        "M5 21v-16a2 2 0 0 1 2 -2h10a2 2 0 0 1 2 2v16l-3 -2l-2 2l-2 -2l-2 2l-2 -2l-3 2",
        "M9 7h6",
        "M9 11h6",
        "M13 15h2",
    ],
    "wallet": [
        "M17 8v-3a1 1 0 0 0 -1 -1h-10a2 2 0 0 0 0 4h12a1 1 0 0 1 1 1v3"
        "m0 4v3a1 1 0 0 1 -1 1h-12a2 2 0 0 1 -2 -2v-12",
        "M20 12v4h-4a2 2 0 0 1 0 -4h4",
    ],
    "scan": [
        "M4 8v-2a2 2 0 0 1 2 -2h2",
        "M4 16v2a2 2 0 0 0 2 2h2",
        "M16 4h2a2 2 0 0 1 2 2v2",
        "M16 20h2a2 2 0 0 0 2 -2v-2",
        "M7 12h10",
    ],
    "gauge": ["circle 12 12 9", "M13.41 10.59l2.59 -2.59", "M7 12a5 5 0 0 1 5 -5"],
    "pie": [
        "M10 3.2a9 9 0 1 0 10.8 10.8a1 1 0 0 0 -1 -1h-6.8a2 2 0 0 1 -2 -2v-7a.9 .9 0 0 0 -1 -.8",
        "M15 3.5a9 9 0 0 1 5.5 5.5h-4.5a1 1 0 0 1 -1 -1v-4.5",
    ],
    "list": ["M9 6h11", "M9 12h11", "M9 18h11", "M5 6l0 .01", "M5 12l0 .01", "M5 18l0 .01"],
    "tag": [
        "circle 6.5 7.5 1",
        "M3 6v5.172a2 2 0 0 0 .586 1.414l7.71 7.71a2.41 2.41 0 0 0 3.408 0l5.592 -5.592"
        "a2.41 2.41 0 0 0 0 -3.408l-7.71 -7.71a2 2 0 0 0 -1.414 -.586h-5.172a3 3 0 0 0 -3 3z",
    ],
    "book": [
        "M3 19a9 9 0 0 1 9 0a9 9 0 0 1 9 0",
        "M3 6a9 9 0 0 1 9 0a9 9 0 0 1 9 0",
        "M3 6v13",
        "M12 6v13",
        "M21 6v13",
    ],
}

_TOKEN = re.compile(r"[MmLlHhVvCcSsAaZz]|[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?")
Point = tuple[float, float]
# An affine map (a, b, c, d, e, f): x' = a x + c y + e, y' = b x + d y + f.
Matrix = tuple[float, float, float, float, float, float]
IDENTITY: Matrix = (1, 0, 0, 1, 0, 0)


def _arc(start: Point, rx: float, ry: float, rotation: float, large: bool, sweep: bool,
         end: Point) -> list[Point]:
    """SVG endpoint arc to points (SVG 1.1 implementation notes, F.6.5)."""

    (x1, y1), (x2, y2) = start, end
    if rx == 0 or ry == 0:
        return [end]
    phi = math.radians(rotation)
    cos_p, sin_p = math.cos(phi), math.sin(phi)
    dx, dy = (x1 - x2) / 2, (y1 - y2) / 2
    x1p = cos_p * dx + sin_p * dy
    y1p = -sin_p * dx + cos_p * dy
    rx, ry = abs(rx), abs(ry)
    scale = x1p**2 / rx**2 + y1p**2 / ry**2
    if scale > 1:
        rx, ry = rx * math.sqrt(scale), ry * math.sqrt(scale)
    numerator = rx**2 * ry**2 - rx**2 * y1p**2 - ry**2 * x1p**2
    denominator = rx**2 * y1p**2 + ry**2 * x1p**2
    coef = math.sqrt(max(0.0, numerator / denominator)) * (-1 if large == sweep else 1)
    cxp, cyp = coef * rx * y1p / ry, -coef * ry * x1p / rx
    cx = cos_p * cxp - sin_p * cyp + (x1 + x2) / 2
    cy = sin_p * cxp + cos_p * cyp + (y1 + y2) / 2

    def angle(ux: float, uy: float, vx: float, vy: float) -> float:
        return math.atan2(ux * vy - uy * vx, ux * vx + uy * vy)

    theta = angle(1, 0, (x1p - cxp) / rx, (y1p - cyp) / ry)
    delta = angle((x1p - cxp) / rx, (y1p - cyp) / ry, (-x1p - cxp) / rx, (-y1p - cyp) / ry)
    if not sweep and delta > 0:
        delta -= 2 * math.pi
    elif sweep and delta < 0:
        delta += 2 * math.pi
    steps = max(8, int(abs(delta) * max(rx, ry) * 4))
    points = []
    for k in range(1, steps + 1):
        t = theta + delta * k / steps
        points.append(
            (
                cos_p * rx * math.cos(t) - sin_p * ry * math.sin(t) + cx,
                sin_p * rx * math.cos(t) + cos_p * ry * math.sin(t) + cy,
            )
        )
    return points


def _cubic(p0: Point, p1: Point, p2: Point, p3: Point) -> list[Point]:
    points = []
    for k in range(1, 25):
        t = k / 24
        u = 1 - t
        points.append(
            (
                u**3 * p0[0] + 3 * u * u * t * p1[0] + 3 * u * t * t * p2[0] + t**3 * p3[0],
                u**3 * p0[1] + 3 * u * u * t * p1[1] + 3 * u * t * t * p2[1] + t**3 * p3[1],
            )
        )
    return points


def path_points(d: str) -> list[tuple[list[Point], bool]]:
    """Subpaths of an SVG path as point lists, each with its closed flag."""

    tokens = _TOKEN.findall(d)
    index = 0
    command = ""
    x = y = 0.0
    start = (0.0, 0.0)
    control: Point | None = None
    subpaths: list[tuple[list[Point], bool]] = []
    current: list[Point] = []

    def number() -> float:
        nonlocal index
        value = float(tokens[index])
        index += 1
        return value

    while index < len(tokens):
        if tokens[index].isalpha():
            command = tokens[index]
            index += 1
        relative = command.islower()
        op = command.upper()
        if op == "Z":
            if current:
                subpaths.append((current, True))
            current = []
            x, y = start
            control = None
            continue
        ox, oy = (x, y) if relative else (0.0, 0.0)
        if op == "M":
            if current:
                subpaths.append((current, False))
            x, y = ox + number(), oy + number()
            start = (x, y)
            current = [(x, y)]
            command = "l" if relative else "L"
            control = None
        elif op == "L":
            x, y = ox + number(), oy + number()
            current.append((x, y))
            control = None
        elif op == "H":
            x = (x if relative else 0.0) + number()
            current.append((x, y))
            control = None
        elif op == "V":
            y = (y if relative else 0.0) + number()
            current.append((x, y))
            control = None
        elif op == "C":
            c1 = (ox + number(), oy + number())
            c2 = (ox + number(), oy + number())
            end = (ox + number(), oy + number())
            current.extend(_cubic((x, y), c1, c2, end))
            control = c2
            x, y = end
        elif op == "S":
            c1 = (2 * x - control[0], 2 * y - control[1]) if control else (x, y)
            c2 = (ox + number(), oy + number())
            end = (ox + number(), oy + number())
            current.extend(_cubic((x, y), c1, c2, end))
            control = c2
            x, y = end
        elif op == "A":
            rx, ry, rotation = number(), number(), number()
            large, sweep = bool(number()), bool(number())
            end = (ox + number(), oy + number())
            current.extend(_arc((x, y), rx, ry, rotation, large, sweep, end))
            x, y = end
            control = None
        else:
            raise ValueError(f"unsupported path command {command!r}")
    if current:
        subpaths.append((current, False))
    return subpaths


def shape_points(shape: str) -> list[tuple[list[Point], bool]]:
    parts = shape.split()
    if parts[0] == "circle":
        cx, cy, r = map(float, parts[1:])
        steps = max(24, int(r * 12))
        return [
            (
                [
                    (cx + r * math.cos(2 * math.pi * k / steps),
                     cy + r * math.sin(2 * math.pi * k / steps))
                    for k in range(steps)
                ],
                True,
            )
        ]
    if parts[0] == "rect":
        x, y, w, h, r = map(float, parts[1:])
        return path_points(
            f"M{x + r} {y}H{x + w - r}a{r} {r} 0 0 1 {r} {r}V{y + h - r}"
            f"a{r} {r} 0 0 1 {-r} {r}H{x + r}a{r} {r} 0 0 1 {-r} {-r}"
            f"V{y + r}a{r} {r} 0 0 1 {r} {-r}z"
        )
    return path_points(shape)


# --- motion -----------------------------------------------------------------


def _bezier(x1: float, y1: float, x2: float, y2: float) -> Callable[[float], float]:
    """A CSS cubic-bezier() timing function."""

    def ease(x: float) -> float:
        t = x
        for _ in range(12):
            dx = 3 * x1 * (1 - t) ** 2 + 6 * (x2 - x1) * t * (1 - t) + 3 * (1 - x2) * t * t
            cx = 3 * x1 * t * (1 - t) ** 2 + 3 * x2 * t * t * (1 - t) + t**3 - x
            if abs(dx) < 1e-7:
                break
            t = min(max(t - cx / dx, 0.0), 1.0)
        return 3 * y1 * t * (1 - t) ** 2 + 3 * y2 * t * t * (1 - t) + t**3

    return ease


EASE_OUT = _bezier(0, 0, 0.58, 1)
EASE_IN_OUT = _bezier(0.42, 0, 0.58, 1)


def _linear(u: float) -> float:
    return u


def keyframes(
    t: float, delay: float, duration: float, frames: list[tuple[float, tuple[float, ...]]],
    ease: Callable[[float], float],
) -> tuple[float, ...]:
    """CSS @keyframes with `both` fill: the first value before, the last after,
    and the timing function applied per interval."""

    progress = (t - delay) / duration
    if progress <= 0:
        return frames[0][1]
    if progress >= 1:
        return frames[-1][1]
    for (p0, v0), (p1, v1) in zip(frames, frames[1:], strict=False):
        if p0 <= progress <= p1:
            u = ease((progress - p0) / (p1 - p0)) if p1 > p0 else 1.0
            return tuple(a + (b - a) * u for a, b in zip(v0, v1, strict=True))
    return frames[-1][1]


def _compose(m: Matrix, n: Matrix) -> Matrix:
    """m after n."""

    a, b, c, d, e, f = m
    a2, b2, c2, d2, e2, f2 = n
    return (
        a * a2 + c * b2, b * a2 + d * b2, a * c2 + c * d2, b * c2 + d * d2,
        a * e2 + c * f2 + e, b * e2 + d * f2 + f,
    )


def css_transform(origin: Point, *, tx: float = 0, ty: float = 0, rotate: float = 0,
                  scale: float = 1) -> Matrix:
    """`transform: translate(tx, ty) rotate(deg) scale(s)` about `origin`."""

    ox, oy = origin
    r = math.radians(rotate)
    cos_r, sin_r = math.cos(r), math.sin(r)
    matrix = (1.0, 0.0, 0.0, 1.0, -ox, -oy)
    matrix = _compose((scale, 0, 0, scale, 0, 0), matrix)
    matrix = _compose((cos_r, sin_r, -sin_r, cos_r, 0, 0), matrix)
    return _compose((1, 0, 0, 1, ox + tx, oy + ty), matrix)


class Pose:
    """How a group of shapes is drawn at one moment."""

    def __init__(self, matrix: Matrix = IDENTITY, opacity: float = 1.0,
                 reveal: float | None = None, fixed_width: bool = False) -> None:
        self.matrix = matrix
        self.opacity = opacity
        # The drawn length in SVG units, as stroke-dashoffset shows it.
        self.reveal = reveal
        # vector-effect: non-scaling-stroke (a squeezed glyph keeps its line).
        self.fixed_width = fixed_width


def _draw(t: float, delay: float, duration: float, length: float) -> Pose:
    # The canvas draws a line with stroke-dasharray 20 and a dashoffset
    # going from 20 to 0, so a short line is complete before the end.
    (offset,) = keyframes(t, delay, duration, [(0, (20.0,)), (1, (0.0,))], EASE_OUT)
    return Pose(reveal=min(length, 20 - offset))


def _move(t: float, delay: float, duration: float, start: Point) -> Pose:
    tx, ty = keyframes(t, delay, duration, [(0, start), (1, (0.0, 0.0))], EASE_OUT)
    return Pose(css_transform((0, 0), tx=tx, ty=ty))


def _ring(t: float) -> Pose:
    angles = [0, 16, -14, 10, -7, 4, -2, 0]
    stops = [0, 0.12, 0.26, 0.40, 0.54, 0.68, 0.82, 1]
    (angle,) = keyframes(t, 0.35, 1.2, [(s, (a,)) for s, a in zip(stops, angles, strict=True)],
                         EASE_IN_OUT)
    return Pose(css_transform((12, 2.4), rotate=angle))


def _buzz(t: float) -> Pose:
    frames: list[tuple[float, tuple[float, ...]]] = [(0, (0.0, 0.0))]
    for k in range(1, 9):
        frames.append((k / 10, (-1.5, -8.0) if k % 2 else (1.5, 8.0)))
    frames.append((1, (0.0, 0.0)))
    tx, angle = keyframes(t, 0.35, 0.9, frames, _linear)
    return Pose(css_transform((12, 12), tx=tx, rotate=angle))


def _seek(t: float) -> Pose:
    tx, ty = keyframes(
        t, 0.35, 0.9,
        [(0, (0, 0)), (0.25, (-2, -2)), (0.5, (2, -2)), (0.75, (-1, 2)), (1, (0, 0))],
        EASE_IN_OUT,
    )
    return Pose(css_transform((12, 12), tx=tx, ty=ty))


def _shake(t: float) -> Pose:
    (tx,) = keyframes(
        t, 0.35, 0.7,
        [(0, (0,)), (0.2, (-3,)), (0.4, (3,)), (0.6, (-2,)), (0.8, (2,)), (1, (0,))],
        EASE_IN_OUT,
    )
    return Pose(css_transform((12, 12), tx=tx))


def _pop(t: float) -> Pose:
    (s,) = keyframes(t, 0.4, 0.5, [(0, (0,)), (0.7, (1.4,)), (1, (1,))], EASE_OUT)
    return Pose(css_transform((8.5, 8.5), scale=s))


def _drop(t: float) -> Pose:
    ty, angle, opacity = keyframes(
        t, 0.35, 0.6, [(0, (-6, -12, 0)), (0.6, (1, 3, 1)), (1, (0, 0, 1))], EASE_OUT
    )
    return Pose(css_transform((12, 12), ty=ty, rotate=angle), opacity=opacity)


def _fan(t: float) -> Pose:
    tx, ty, opacity = keyframes(t, 0.4, 0.5, [(0, (3, 3, 0)), (1, (0, 0, 1))], EASE_OUT)
    return Pose(css_transform((0, 0), tx=tx, ty=ty), opacity=opacity)


def _lid(t: float) -> Pose:
    ty, angle = keyframes(
        t, 0.35, 0.9, [(0, (0, 0)), (0.35, (-2.5, -16)), (0.6, (-2.5, -16)), (1, (0, 0))],
        EASE_IN_OUT,
    )
    # transform-box: fill-box with origin 0% 100% -- the lid's bottom-left.
    return Pose(css_transform((3, 6), ty=ty, rotate=angle))


# --- r136: the 記帳 motions (the canvas's CSS, timed in seconds) -------------

Stops = list[tuple[float, tuple[float, ...], Callable[[float], float] | None]]


def timeline(t: float, stops: Stops) -> tuple[float, ...]:
    """CSS keyframes at absolute times: the first value before, the last
    after; each stop's easing runs to the next stop."""

    if t <= stops[0][0]:
        return stops[0][1]
    for (t0, v0, ease), (t1, v1, _) in zip(stops, stops[1:], strict=False):
        if t0 <= t <= t1:
            u = (ease or _linear)((t - t0) / (t1 - t0)) if t1 > t0 else 1.0
            return tuple(a + (b - a) * u for a, b in zip(v0, v1, strict=True))
    return stops[-1][1]


def shape_length(shape: str) -> float:
    total = 0.0
    for points, closed in shape_points(shape):
        if closed:
            points = [*points, points[0]]
        total += sum(math.hypot(x1 - x0, y1 - y0)
                     for (x0, y0), (x1, y1) in zip(points, points[1:], strict=False))
    return total


def _write(name: str, index: int, t0: float, t1: float) -> Callable[[float], Pose]:
    """The line drawn from its start (pathLength 1, dashoffset 1 to 0)."""

    length = shape_length(ICONS[name][index])

    def pose(t: float) -> Pose:
        (part,) = timeline(t, [(t0, (0.0,), EASE_OUT), (t1, (1.0,), None)])
        return Pose(reveal=length * part)

    return pose


def _print(t: float) -> Pose:
    ty, opacity = timeline(t, [(0.35, (5, 0), EASE_OUT), (0.7, (-0.6, 1), EASE_IN_OUT),
                               (0.85, (0, 1), None)])
    return Pose(css_transform((0, 0), ty=ty), opacity=opacity)


def _wallet_pulse(t: float) -> Matrix:
    (s,) = timeline(t, [(0.85, (1,), EASE_IN_OUT), (1.05, (1.08,), EASE_IN_OUT),
                        (1.25, (1,), None)])
    return css_transform((12, 12), scale=s)


def _wallet(t: float) -> Pose:
    return Pose(_wallet_pulse(t))


def _clasp(t: float) -> Pose:
    tx, opacity = timeline(t, [(0.35, (5, 0), EASE_OUT), (0.7, (-0.8, 1), EASE_IN_OUT),
                               (0.85, (0, 1), None)])
    return Pose(_compose(_wallet_pulse(t), css_transform((0, 0), tx=tx)), opacity=opacity)


def _focus(t: float) -> Pose:
    s, opacity = timeline(t, [(0.35, (1.18, 0), EASE_OUT), (0.7, (1, 1), None)])
    return Pose(css_transform((12, 12), scale=s), opacity=opacity)


def _sweep(t: float) -> Pose:
    (ty,) = timeline(t, [(0.35, (0,), EASE_IN_OUT), (0.65, (-5,), EASE_IN_OUT),
                         (1.05, (5,), EASE_IN_OUT), (1.3, (0,), None)])
    return Pose(css_transform((0, 0), ty=ty))


def _needle(t: float) -> Pose:
    (angle,) = timeline(t, [(0.35, (-180,), EASE_OUT), (0.89, (10,), EASE_IN_OUT),
                            (1.07, (-4,), EASE_IN_OUT), (1.25, (0,), None)])
    return Pose(css_transform((12, 12), rotate=angle))


def _slice(t: float) -> Pose:
    tx, ty, opacity = timeline(t, [(0.75, (3, -3, 0), EASE_OUT),
                                   (1.05, (-0.4, 0.4, 1), EASE_IN_OUT), (1.25, (0, 0, 1), None)])
    return Pose(css_transform((0, 0), tx=tx, ty=ty), opacity=opacity)


def _dot(t0: float, centre: Point) -> Callable[[float], Pose]:
    def pose(t: float) -> Pose:
        (s,) = timeline(t, [(t0, (0,), EASE_OUT), (t0 + 0.21, (1.5,), EASE_IN_OUT),
                            (t0 + 0.35, (1,), None)])
        return Pose(css_transform(centre, scale=s))

    return pose


def _sway(t: float) -> Pose:
    stops: Stops = [(0.35, (0,), EASE_IN_OUT), (0.55, (-14,), EASE_IN_OUT),
                    (0.75, (10,), EASE_IN_OUT), (0.95, (-6,), EASE_IN_OUT),
                    (1.15, (3,), EASE_IN_OUT), (1.35, (0,), None)]
    (angle,) = timeline(t, stops)
    return Pose(css_transform((6.5, 7.5), rotate=angle))


def _open(t: float) -> Pose:
    sx, opacity = timeline(t, [(0.35, (0.1, 0), EASE_OUT), (0.75, (1.06, 1), EASE_IN_OUT),
                               (0.95, (1, 1), None)])
    # scaleX about x = 12, each line keeping its width.
    return Pose((sx, 0, 0, 1, 12 - 12 * sx, 0), opacity=opacity, fixed_width=True)


# name -> [(shape indexes, motion)]; shapes left out stay still.
MOTIONS: dict[str, list[tuple[list[int], Callable[[float], Pose]]]] = {
    "note": [([2], lambda t: _draw(t, 0.35, 0.45, 6)), ([3], lambda t: _draw(t, 0.75, 0.35, 4))],
    # The two halves start apart and meet (the upper-right half is path 0).
    "link": [([0], lambda t: _move(t, 0.35, 0.6, (3, -3))),
             ([1], lambda t: _move(t, 0.35, 0.6, (-3, 3)))],
    "photo": [([1], _pop)],
    "file": [([0], _drop)],
    "summary": [([0], lambda t: _draw(t, 0.35, 0.35, 16)), ([1], lambda t: _draw(t, 0.5, 0.35, 16)),
                ([2], lambda t: _draw(t, 0.65, 0.3, 10)), ([3], lambda t: _draw(t, 0.8, 0.3, 7))],
    "bell": [([0, 1], _ring)],
    "alarm": [([0, 1, 2, 3], _buzz)],
    "search": [([0, 1], _seek)],
    "photos": [([1], _fan)],
    "trash": [([0, 1], _lid)],
    "searchx": [([0, 1, 2, 3], _shake)],
    # r136: 記帳 -- printed, slid in, scanned, swung, filled, listed, swayed, opened.
    "receipt": [([0], _print), ([1], _write("receipt", 1, 0.85, 1.1)),
                ([2], _write("receipt", 2, 1.0, 1.25)), ([3], _write("receipt", 3, 1.15, 1.4))],
    "wallet": [([0], _wallet), ([1], _clasp)],
    "scan": [([0, 1, 2, 3], _focus), ([4], _sweep)],
    "gauge": [([1], _needle), ([2], _write("gauge", 2, 0.35, 0.7))],
    "pie": [([0], _write("pie", 0, 0.35, 0.95)), ([1], _slice)],
    "list": [([3], _dot(0.35, (5, 6))), ([4], _dot(0.5, (5, 12))), ([5], _dot(0.65, (5, 18))),
             ([0], _write("list", 0, 0.4, 0.75)), ([1], _write("list", 1, 0.55, 0.9)),
             ([2], _write("list", 2, 0.7, 1.05))],
    "tag": [([0, 1], _sway)],
    "book": [([0, 1, 2, 3, 4], _open)],
}
MOTION_SECONDS = 1.6
ANIMATED_COLOURS = {"searchx": ["", "-light"], "trash": ["", "-alert"],
                    **{name: ["-ink"] for name in LEDGER_ICONS}}


# --- drawing ------------------------------------------------------------------


def _truncate(points: list[Point], length: float) -> list[Point]:
    kept = [points[0]]
    remaining = length
    for (x0, y0), (x1, y1) in zip(points, points[1:], strict=False):
        step = math.hypot(x1 - x0, y1 - y0)
        if step >= remaining:
            if step:
                u = remaining / step
                kept.append((x0 + (x1 - x0) * u, y0 + (y1 - y0) * u))
            return kept
        kept.append((x1, y1))
        remaining -= step
    return kept


def _stroke(mask: Image.Image, shape: str, pose: Pose) -> None:
    size = mask.size[0]
    unit = size / VIEWBOX
    a, b, c, d, e, f = pose.matrix
    stretch = 1.0 if pose.fixed_width else math.sqrt(abs(a * d - b * c))
    width = STROKE_WIDTH * unit * stretch
    if width < 0.5 or pose.reveal == 0:
        return
    radius = width / 2
    draw = ImageDraw.Draw(mask)
    for points, closed in shape_points(shape):
        if closed:
            points = [*points, points[0]]
        if pose.reveal is not None:
            points = _truncate(points, pose.reveal)
        scaled = [((a * x + c * y + e) * unit, (b * x + d * y + f) * unit) for x, y in points]
        if len(scaled) > 1:
            draw.line(scaled, fill=255, width=max(1, round(width)), joint="curve")
        # Round caps and joins, as the design's stroke-linecap/linejoin.
        for px, py in scaled:
            draw.ellipse((px - radius, py - radius, px + radius, py + radius), fill=255)


def draw_mask(shapes: list[str], poses: dict[int, Pose] | None = None) -> Image.Image:
    size = OUTPUT_SIZE * SUPERSAMPLE
    mask = Image.new("L", (size, size), 0)
    for index, shape in enumerate(shapes):
        pose = (poses or {}).get(index, Pose())
        if pose.opacity >= 1:
            _stroke(mask, shape, pose)
            continue
        layer = Image.new("L", mask.size, 0)
        _stroke(layer, shape, pose)
        mask = ImageChops.lighter(mask, layer.point(lambda v, o=pose.opacity: round(v * o)))
    return mask.resize((OUTPUT_SIZE, OUTPUT_SIZE), Image.Resampling.LANCZOS)


def _coloured(mask: Image.Image, colour: tuple[int, int, int, float]) -> Image.Image:
    red, green, blue, opacity = colour
    image = Image.new("RGBA", mask.size, (red, green, blue, 0))
    image.putalpha(mask if opacity >= 1 else mask.point(lambda v: round(v * opacity)))
    return image


def animation_masks(name: str) -> list[Image.Image]:
    frames = []
    for k in range(round(MOTION_SECONDS * 1000 / FRAME_MS) + 1):
        t = k * FRAME_MS / 1000
        poses: dict[int, Pose] = {}
        for indexes, motion in MOTIONS[name]:
            pose = motion(t)
            poses.update({index: pose for index in indexes})
        frames.append(draw_mask(ICONS[name], poses))
    return frames


def save_animation(path: Path, still: Image.Image, frames: list[Image.Image]) -> None:
    """An APNG that plays once (num_plays 1) and ends on the finished glyph.
    Its default image, which clients without APNG support show, is the
    finished glyph as well. Identical neighbouring frames are merged."""

    kept = [frames[0]]
    durations = [FRAME_MS]
    for frame in frames[1:]:
        if frame.tobytes() == kept[-1].tobytes():
            durations[-1] += FRAME_MS
        else:
            kept.append(frame)
            durations.append(FRAME_MS)
    still.save(
        path,
        save_all=True,
        append_images=kept,
        default_image=True,
        duration=durations,
        loop=1,
        disposal=1,
        blend=0,
        optimize=True,
    )


def main() -> None:
    output = Path(sys.argv[1] if len(sys.argv) > 1 else "app/static/icons")
    output.mkdir(parents=True, exist_ok=True)
    written = 0
    for name, shapes in ICONS.items():
        mask = draw_mask(shapes)
        colours = ONLY_COLOURS.get(name) or {**COLOURS, **EXTRA_COLOURS.get(name, {})}
        for suffix, colour in colours.items():
            _coloured(mask, colour).save(output / f"{name}{suffix}.png", optimize=True)
            written += 1
        if name in MOTIONS:
            masks = animation_masks(name)
            for suffix in ANIMATED_COLOURS.get(name, [""]):
                colour = colours[suffix]
                save_animation(
                    output / f"{name}{suffix}-anim.png",
                    _coloured(mask, colour),
                    [_coloured(frame, colour) for frame in masks],
                )
                written += 1
    print(f"{written} icons written to {output}")


if __name__ == "__main__":
    main()
