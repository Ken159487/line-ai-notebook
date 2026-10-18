"""The moving parts of the 記帳 cards (r136): numbers that roll and bars
that grow, drawn as APNGs that play once.

The user asked (2026-10-15) 「…
」. LINE cards cannot move text or
boxes; only an image with `animated: true` moves, at most ten in a message,
each under 300 KB. So these parts are images, on the canvas's timeline (the
icons' one): 0.35 s still, about a second of movement, 1.6 s in all.

- A digit is a reel of random digits that slows down and stops on the right
  one; the reels stop left to right. Other characters (「…」「…」「…」)
  stand still.
- A bar grows from nothing to its length; the weekly bars one after another.

Each image is drawn on the colour it sits on (no transparency), in a small
palette, at three times its size on the card. Only digits and signs are
drawn -- the Chinese words stay card text over or beside the image.

A card names an image by a signed spec (`art_url`), so /art/{token} draws
only what Nota asked for; drawn images are kept on the Pi.
"""

from __future__ import annotations

import hashlib
import io
import json
import random
import uuid
from collections.abc import Callable, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

from itsdangerous import BadSignature, URLSafeSerializer
from PIL import Image, ImageDraw, ImageFont

SCALE = 3
FRAME_MS = 40
SECONDS = 1.6
ROLL_START = 0.35
LAND_FIRST = 0.95
LAND_STEP = 0.07
LAND_LAST = 1.4
GROW_START = 0.35
GROW_SECONDS = 0.9
GROW_STEP = 0.06
ART_SALT = "nota-ledger-art"
MAX_TOKEN = 1500
MAX_BYTES = 300_000
FONTS = {
    True: ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "DejaVuSans-Bold.ttf"),
    False: ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "DejaVuSans.ttf"),
}


def _bezier(x1: float, y1: float, x2: float, y2: float) -> Callable[[float], float]:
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


ROLL_EASE = _bezier(0.2, 0.55, 0.25, 1)
GROW_EASE = _bezier(0.2, 0.7, 0.3, 1)


@lru_cache(maxsize=32)
def font(size: int, bold: bool = True) -> Any:
    for candidate in FONTS[bold]:
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def _rgb(colour: str) -> tuple[int, int, int]:
    colour = colour.lstrip("#")
    return int(colour[0:2], 16), int(colour[2:4], 16), int(colour[4:6], 16)


def _progress(t: float, start: float, end: float, ease: Callable[[float], float]) -> float:
    if t <= start:
        return 0.0
    if t >= end:
        return 1.0
    return ease((t - start) / (end - start))


def grown(t: float, index: int = 0) -> float:
    start = GROW_START + GROW_STEP * index
    return _progress(t, start, start + GROW_SECONDS, GROW_EASE)


# --- rolling text ------------------------------------------------------------------


class Roller:
    """One line of text whose digits roll: where each character sits, and how
    to draw it at a moment."""

    def __init__(self, text: str, size: int, bold: bool, seed: str) -> None:
        self.text = text
        self.font = font(size * SCALE, bold)
        self.size = size * SCALE
        self.cell = round(self.size * 1.18)
        self.ascent = round(self.size * 0.95)
        rng = random.Random(seed)
        self.reels: list[list[str] | None] = []
        column = 0
        for ch in text:
            if ch.isdigit():
                length = 9 + 2 * column
                self.reels.append([str(rng.randrange(10)) for _ in range(length - 1)] + [ch])
                column += 1
            else:
                self.reels.append(None)
        self.digit_width = max(self.font.getlength(d) for d in "0123456789")
        self._strips: dict[tuple[Any, ...], Image.Image] = {}

    def advance(self, ch: str) -> float:
        return self.digit_width if ch.isdigit() else self.font.getlength(ch)

    @property
    def width(self) -> float:
        return sum(self.advance(ch) for ch in self.text)

    def _strip(self, column: int, fill: tuple[int, int, int],
               background: tuple[int, int, int]) -> Image.Image:
        """A reel drawn once, top to bottom; a frame shows a window of it."""

        key = (column, fill, background)
        strip = self._strips.get(key)
        if strip is None:
            reel = [r for r in self.reels if r is not None][column]
            width = round(self.digit_width)
            strip = Image.new("RGB", (width, self.cell * (len(reel) + 1)), background)
            strip_draw = ImageDraw.Draw(strip)
            for index, digit in enumerate(reel):
                strip_draw.text((width / 2, index * self.cell + self.ascent), digit,
                                font=self.font, fill=fill, anchor="ms")
            self._strips[key] = strip
        return strip

    def draw(self, image: Image.Image, x: float, top: int, t: float, fill: tuple[int, int, int],
             background: tuple[int, int, int]) -> None:
        """Draw at `x` with the cell's top at `top`."""

        draw = ImageDraw.Draw(image)
        baseline = top + self.ascent
        column = 0
        for ch, reel in zip(self.text, self.reels, strict=True):
            if reel is None:
                draw.text((x, baseline), ch, font=self.font, fill=fill, anchor="ls")
                x += self.advance(ch)
                continue
            land = min(LAND_FIRST + LAND_STEP * column, LAND_LAST)
            position = (len(reel) - 1) * _progress(t, ROLL_START, land, ROLL_EASE)
            strip = self._strip(column, fill, background)
            offset = round(position * self.cell)
            window = strip.crop((0, offset, strip.width, offset + self.cell))
            image.paste(window, (round(x), top))
            x += self.digit_width
            column += 1


# --- the images -------------------------------------------------------------------


Drawing = tuple[int, int, Callable[[float], Image.Image]]


def amount_art(spec: Sequence[Any]) -> Drawing:
    """["a", prefix, value, background, ink, size]: 「…」 -- the
    prefix still and small, the digits rolling."""

    _, prefix, value, background, ink, size = spec
    small = font(round(size * 0.375) * SCALE, True)
    roller = Roller(str(value), int(size), True, f"a{prefix}{value}")
    prefix_width = small.getlength(str(prefix))
    width = round(prefix_width + roller.width + 2 * SCALE)
    height = roller.cell + 2 * SCALE
    bg, fg = _rgb(background), _rgb(ink)

    def at(t: float) -> Image.Image:
        image = Image.new("RGB", (width, height), bg)
        ImageDraw.Draw(image).text((0, SCALE + roller.ascent), str(prefix), font=small, fill=fg,
                                   anchor="ls")
        roller.draw(image, prefix_width, SCALE, t, fg, bg)
        return image

    return width, height, at


def _bar(draw: ImageDraw.ImageDraw, box: tuple[float, float, float, float], share: float,
         fill: tuple[int, int, int], track: tuple[int, int, int]) -> None:
    left, top, right, bottom = box
    radius = (bottom - top) / 2
    draw.rounded_rectangle(box, radius=radius, fill=track)
    if share > 0:
        end = max(left + 2 * radius, left + (right - left) * min(share, 1.0))
        draw.rounded_rectangle((left, top, end, bottom), radius=radius, fill=fill)


def row_art(spec: Sequence[Any]) -> Drawing:
    """["r", value, tail, share, background, number, muted, fill, track, width,
    size, bar, index, bold]: a number on the right (「…」 rolling, then 「…
」 or 「…」 still, in `muted`) over a bar in `fill` that grows.
    The words on the left are card text over the image."""

    (_, value, tail, share, background, ink, muted, fill, track, width, size, bar, index,
     bold) = spec
    roller = Roller(str(value), int(size), bool(bold), f"r{value}{tail}{index}")
    tail_font = font(max(1, int(size) - 2) * SCALE, False)
    tail_width = tail_font.getlength(str(tail))
    full = int(width) * SCALE
    bar_height = int(bar) * SCALE
    gap = 6 * SCALE if bar_height else 0
    height = roller.cell + gap + bar_height
    bg, fg, soft, under = _rgb(background), _rgb(ink), _rgb(muted), _rgb(track)
    bar_fill = _rgb(fill)
    number_x = full - tail_width - roller.width

    def at(t: float) -> Image.Image:
        image = Image.new("RGB", (full, height), bg)
        roller.draw(image, number_x, 0, t, fg, bg)
        if tail:
            ImageDraw.Draw(image).text((full - tail_width, roller.ascent), str(tail),
                                       font=tail_font, fill=soft, anchor="ls")
        if bar_height:
            _bar(ImageDraw.Draw(image), (0, height - bar_height, full - 1, height - 1),
                 float(share) * grown(t, int(index)), bar_fill, under)
        return image

    return full, height, at


def weeks_art(spec: Sequence[Any]) -> Drawing:
    """["w", [[label, value, share], ...], highlight, background, ink, muted,
    track, width]: weekly bars rising one after another, each with its total
    rolling above it and its days below."""

    _, columns, highlight, background, ink, muted, track, width = spec
    full = int(width) * SCALE
    height = 100 * SCALE
    gap = 14 * SCALE
    count = max(1, len(columns))
    column_width = (full - gap * (count - 1)) / count
    rollers = [Roller(str(value), 12, False, f"w{label}{value}{i}")
               for i, (label, value, _) in enumerate(columns)]
    label_font = font(11 * SCALE, False)
    bg, fg, soft, under = _rgb(background), _rgb(ink), _rgb(muted), _rgb(track)
    label_height = 16 * SCALE
    top_room = rollers[0].cell + 6 * SCALE if rollers else 0
    tallest = height - label_height - top_room - 6 * SCALE

    def at(t: float) -> Image.Image:
        image = Image.new("RGB", (full, height), bg)
        draw = ImageDraw.Draw(image)
        for i, ((label, _, share), roller) in enumerate(zip(columns, rollers, strict=True)):
            left = i * (column_width + gap)
            bar_full = max(4 * SCALE, tallest * float(share))
            bar_now = bar_full * grown(t, i)
            bottom = height - label_height - 2 * SCALE
            if bar_now >= 1:
                draw.rounded_rectangle(
                    (left, bottom - bar_now, left + column_width - 1, bottom),
                    radius=min(6 * SCALE, bar_now / 2),
                    fill=fg if i == int(highlight) else under,
                )
            number_top = round(bottom - bar_full - 6 * SCALE - roller.cell)
            roller.draw(image, left + (column_width - roller.width) / 2, number_top, t, fg, bg)
            draw.text((left + column_width / 2, height - 2 * SCALE), str(label), font=label_font,
                      fill=soft, anchor="ms")
        return image

    return full, height, at


def stats_art(spec: Sequence[Any]) -> Drawing:
    """["s", [value, value, value], background, ink, width]: three figures in
    three equal columns (本月收入 / 本月支出 / 結餘), rolling."""

    _, values, background, ink, width = spec
    full = int(width) * SCALE
    gap = 8 * SCALE
    column_width = (full - 2 * gap) / 3
    rollers = [Roller(str(value), 15, True, f"s{value}{i}") for i, value in enumerate(values)]
    height = rollers[0].cell + 2 * SCALE
    bg, fg = _rgb(background), _rgb(ink)

    def at(t: float) -> Image.Image:
        image = Image.new("RGB", (full, height), bg)
        for i, roller in enumerate(rollers):
            roller.draw(image, i * (column_width + gap), SCALE, t, fg, bg)
        return image

    return full, height, at


KINDS: dict[str, Callable[[Sequence[Any]], Drawing]] = {
    "a": amount_art, "r": row_art, "w": weeks_art, "s": stats_art,
}


def frames(spec: Sequence[Any]) -> list[Image.Image]:
    _, _, at = KINDS[str(spec[0])](spec)
    return [at(k * FRAME_MS / 1000) for k in range(round(SECONDS * 1000 / FRAME_MS) + 1)]


def render(spec: Sequence[Any]) -> bytes:
    """The APNG for a spec: plays once, and its default image (what a client
    that does not animate shows) is the finished picture."""

    drawn = frames(spec)
    final = drawn[-1]
    palette = final.quantize(colors=48, method=Image.Quantize.MEDIANCUT)

    def flat(frame: Image.Image) -> Image.Image:
        return frame.quantize(palette=palette, dither=Image.Dither.NONE)

    kept = [flat(drawn[0])]
    durations = [FRAME_MS]
    for frame in drawn[1:]:
        converted = flat(frame)
        if converted.tobytes() == kept[-1].tobytes():
            durations[-1] += FRAME_MS
        else:
            kept.append(converted)
            durations.append(FRAME_MS)
    output = io.BytesIO()
    flat(final).save(
        output, format="PNG", save_all=True, append_images=kept, default_image=True,
        duration=durations, loop=1, disposal=0, blend=0, compress_level=6,
    )
    return output.getvalue()


def size_of(spec: Sequence[Any]) -> tuple[int, int]:
    """The image's size on the card, in px (a third of the drawn size)."""

    width, height, _ = KINDS[str(spec[0])](spec)
    return round(width / SCALE), round(height / SCALE)


# --- links ------------------------------------------------------------------------


def _serializer(secret: str) -> URLSafeSerializer:
    return URLSafeSerializer(secret, salt=ART_SALT)


def art_token(secret: str, spec: Sequence[Any]) -> str:
    return _serializer(secret).dumps(list(spec))


def read_token(secret: str, token: str) -> list[Any] | None:
    if len(token) > MAX_TOKEN:
        return None
    try:
        spec = _serializer(secret).loads(token)
    except BadSignature:
        return None
    return spec if isinstance(spec, list) and spec and spec[0] in KINDS else None


def art_dir(settings: Any) -> Path:
    return Path(settings.download_cache_dir).parent / "card-art"


def cached(folder: Path, token: str, spec: Sequence[Any]) -> bytes:
    """The drawn image, from the Pi's copy when there is one."""

    name = hashlib.sha256(token.encode()).hexdigest()[:40] + ".png"
    path = folder / name
    try:
        return path.read_bytes()
    except OSError:
        pass
    data = render(spec)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(f"{path.stem}.{uuid.uuid4().hex}.tmp")
        partial.write_bytes(data)
        partial.replace(path)
    except OSError:
        pass
    return data


class ArtLinks:
    """What a card builder calls to name an image: spec → (url, width, height).
    It keeps what it named, so the images can be drawn while the reply is on
    its way -- LINE asks for them the moment the card shows."""

    def __init__(self, base_url: str, secret: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.secret = secret
        self.named: list[tuple[str, list[Any]]] = []

    def __call__(self, spec: Sequence[Any]) -> tuple[str, int, int]:
        width, height = size_of(spec)
        token = art_token(self.secret, spec)
        self.named.append((token, list(spec)))
        return f"{self.base_url}/art/{token}", width, height

    def draw_ahead(self, folder: Path) -> None:
        """Draw every image named so far into the Pi's copies."""

        for token, spec in self.named:
            try:
                cached(folder, token, spec)
            except Exception:  # noqa: BLE001 - the route draws it on request instead
                continue


def spec_json(spec: Sequence[Any]) -> str:
    return json.dumps(list(spec), ensure_ascii=False)
