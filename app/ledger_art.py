"""The moving parts of the 記帳 cards (r136): numbers that roll and bars
that grow, drawn as APNGs that play once.

The user asked (2026-10-15) 「…
」. LINE cards cannot move text or
boxes; only an image with `animated: true` moves, at most ten in a message,
each under 300 KB. So these parts are images, on the canvas's timeline (the
icons' one): 0.35 s still, about a second of movement, 1.6 s in all.

- A number is not there at first (r175: 「…」). Its
  characters drop in left to right, the comma with them; each digit's place
  scrambles through symbols and digits in grey, and then the way iOS changes
  a number (the user's own rolling-digits, a port of rolly) the scramble
  leaves downward while the right digit drops in and springs into place, left
  to right. Words before the number (「…」) stand still.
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
import math
import random
import threading
import uuid
from collections.abc import Callable, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

from itsdangerous import BadSignature, URLSafeSerializer
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SCALE = 3
# r174: 「…」 -- 50 a second (it was 25). LINE does not play an
# animated image over 300 KB: at 50, in 16 colours, the cards' images stay
# under it; a larger one takes fewer frames.
FPS = 50
FEWER_FPS = (40, 30)
COLOURS = 16
FRAME_MS = round(1000 / FPS)
MAX_BYTES = 290 * 1024
SECONDS = 1.6
ROLL_START = 0.35
CASCADE = 0.15  # the columns start left to right across this long
# r175: then each digit's place scrambles until it settles, the first at
# SETTLE_FIRST and the last SETTLE_SPREAD later: time left to spring home.
SETTLE_FIRST = 0.8
SETTLE_SPREAD = 0.3
CHANGE = 0.06  # a new scrambled character this often
SCRAMBLE = "#$%&@?*+=<>0123456789"
SCRAMBLE_INK = 0.65  # how much of the number's colour a scrambled one has
# rolling-digits.js's constants: offsets and blur in line heights, and each
# channel's spring as (response, damping).
ENTRY = 0.59375
BORN = 0.3984375
SIGMA = 0.16
SPRINGS = ((0.353, 0.55), (0.278, 1.0), (0.276, 1.0), (0.398, 0.91))  # dy, scale, alpha, blur
GROW_START = 0.35
GROW_SECONDS = 0.9
GROW_STEP = 0.06
ART_SALT = "nota-ledger-art"
# Bump when the drawing changes. An image is named by what it shows, so without
# this the Pi's copy and the phone's (LINE keeps one by address) are the old
# drawing for any amount seen before.
ART_VERSION = "2"
MAX_TOKEN = 1500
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

# A digit at a moment: (offset down in line heights, scale, opacity, blur).
State = tuple[float, float, float, float]
REST: State = (0.0, 1.0, 1.0, 0.0)
ABOVE: State = (-ENTRY, BORN, 0.0, SIGMA)  # where a character comes from
BELOW: State = (ENTRY, BORN, 0.0, SIGMA)  # where a scrambled one goes


def spring(t: float, response: float, damping: float) -> float:
    """A spring's step response: 0 at the start, 1 when settled."""

    if t <= 0:
        return 0.0
    w = 2 * math.pi / response
    if damping >= 1:
        return 1 - math.exp(-w * t) * (1 + w * t)
    wd = w * math.sqrt(1 - damping * damping)
    return 1 - math.exp(-damping * w * t) * (
        math.cos(wd * t) + (damping * w / wd) * math.sin(wd * t)
    )


def _between(start: State, end: State, t: float) -> State:
    dy, scale, alpha, blur = (
        a + (b - a) * spring(t, *channel)
        for a, b, channel in zip(start, end, SPRINGS, strict=True)
    )
    return dy, scale, alpha, blur


@lru_cache(maxsize=128)
def _faded(alpha: float) -> list[int]:
    """The table that fades a mask to `alpha` (given to two places)."""

    return [round(value * alpha) for value in range(256)]


class Roller:
    """One line of text that drops in and unscrambles: where each character
    sits, and how to draw it at a moment."""

    def __init__(self, text: str, size: int, bold: bool) -> None:
        self.text = text
        self.font = font(size * SCALE, bold)
        self.size = size * SCALE
        self.cell = round(self.size * 1.18)
        self.ascent = round(self.size * 0.95)
        last = max(1, len(text) - 1)

        def frame(seconds: float) -> float:
            # In whole frames, so the columns pass through the same states and
            # one worked out once serves them all.
            return round(seconds * FPS) / FPS

        # For each character, the comma too: what it is, when it appears and,
        # for a digit, when it stops scrambling.
        self.columns: list[tuple[str, float, float]] = [
            (ch, frame(ROLL_START + CASCADE * column / last),
             frame(SETTLE_FIRST + SETTLE_SPREAD * column / last))
            for column, ch in enumerate(text)
        ]
        self.digit_width = max(self.font.getlength(d) for d in "0123456789")
        # Room around a digit for its blur and travel; further out it has all
        # but faded, and every pixel here is worked on in every frame.
        self.pad_x = round(self.cell * 0.3)
        self.pad_y = round(self.cell * 0.25)
        self._masks: dict[str, Image.Image] = {}
        self._moved: dict[tuple[str, State], Image.Image] = {}

    def advance(self, ch: str) -> float:
        return self.digit_width if ch.isdigit() else self.font.getlength(ch)

    @property
    def width(self) -> float:
        return sum(self.advance(ch) for ch in self.text)

    def scrambled(self, column: int, t: float) -> str:
        """What a column shows while it scrambles: the same for the same
        drawing every time it is made."""

        step = int(t / CHANGE + 1e-6)
        return random.Random(f"{self.text}:{column}:{step}").choice(SCRAMBLE)

    def layers(self, column: int, t: float) -> list[tuple[str, State, bool]]:
        """What one column shows at `t`, each with whether it is scrambled;
        nothing before its time."""

        ch, appear, settle = self.columns[column]
        if t <= appear:
            return []
        if not ch.isdigit():
            return [(ch, _between(ABOVE, REST, t - appear), False)]
        if t <= settle:
            return [(self.scrambled(column, t), _between(ABOVE, REST, t - appear), True)]
        leaving = _between(_between(ABOVE, REST, settle - appear), BELOW, t - settle)
        return [(self.scrambled(column, settle), leaving, True),
                (ch, _between(ABOVE, REST, t - settle), False)]

    def _mask(self, ch: str) -> Image.Image:
        mask = self._masks.get(ch)
        if mask is None:
            width = round(self.advance(ch))
            mask = Image.new("L", (width + 2 * self.pad_x, self.cell + 2 * self.pad_y), 0)
            ImageDraw.Draw(mask).text((self.pad_x + width / 2, self.pad_y + self.ascent), ch,
                                      font=self.font, fill=255, anchor="ms")
            self._masks[ch] = mask
        return mask

    def _place(self, image: Image.Image, ch: str, state: State, x: float, top: int,
               fill: tuple[int, int, int]) -> None:
        dy, scale, alpha, blur = state
        if alpha < 0.02:
            return
        key = (ch, (round(dy, 3), round(scale, 3), round(alpha, 2), round(blur, 3)))
        mask = self._moved.get(key)  # the state rounded, so frames share it
        if mask is None:
            mask = self._moved[key] = self._worked(*key)
        image.paste(fill, (round(x) - self.pad_x, top - self.pad_y), mask)

    def _worked(self, ch: str, state: State) -> Image.Image:
        """The digit as it looks in one state."""

        dy, scale, alpha, blur = state
        mask = self._mask(ch)
        down, soft = dy * self.cell, blur * self.cell
        # Within half a pixel of its place it is simply there: the same frame
        # again, which the APNG keeps once.
        if abs(down) >= 0.5 or abs(scale - 1) >= 0.005 or alpha < 0.98 or soft >= 0.5:
            # A blurred digit is worked at half size: no one can tell, and it
            # is four times quicker on the Pi.
            half = 2 if soft > 4 else 1
            small = mask.reduce(half) if half > 1 else mask
            cx, cy = mask.width / 2 / half, mask.height / 2 / half
            # Output to input: scale about the digit's centre, then move down.
            small = small.transform(
                small.size, Image.Transform.AFFINE,
                (1 / scale, 0, cx - cx / scale, 0, 1 / scale, cy - (cy + down / half) / scale),
                resample=Image.Resampling.BILINEAR,
            )
            if soft >= 0.5:
                small = small.filter(ImageFilter.GaussianBlur(soft / half))
            if half > 1:
                small = small.resize(mask.size, Image.Resampling.BILINEAR)
            if alpha < 1:
                small = small.point(_faded(max(0.0, alpha)))
            mask = small
        return mask

    def draw(self, image: Image.Image, x: float, top: int, t: float, fill: tuple[int, int, int],
             background: tuple[int, int, int]) -> None:
        """Draw at `x` with the cell's top at `top`."""

        faint = tuple(round(b + (f - b) * SCRAMBLE_INK)
                      for f, b in zip(fill, background, strict=True))
        for column, ch in enumerate(self.text):
            width = self.advance(ch)
            # Settled by the end: the finished picture is the plain characters.
            shown = [(ch, REST, False)] if t >= SECONDS else self.layers(column, t)
            for drawn, state, noise in shown:
                # A symbol of another width sits in the middle of the place.
                self._place(image, drawn, state, x + (width - self.advance(drawn)) / 2, top,
                            faint if noise else fill)
            x += width


# --- the images -------------------------------------------------------------------


Drawing = tuple[int, int, Callable[[float], Image.Image]]


def amount_art(spec: Sequence[Any]) -> Drawing:
    """["a", prefix, value, background, ink, size]: 「…」 -- the
    prefix still and small, the digits rolling."""

    _, prefix, value, background, ink, size = spec
    small = font(round(size * 0.375) * SCALE, True)
    roller = Roller(str(value), int(size), True)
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
    roller = Roller(str(value), int(size), bool(bold))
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
    rollers = [Roller(str(value), 12, False) for _, value, _ in columns]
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
    rollers = [Roller(str(value), 15, True) for value in values]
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


def frames(spec: Sequence[Any], fps: int = FPS) -> list[Image.Image]:
    _, _, at = KINDS[str(spec[0])](spec)
    count = round(SECONDS * fps)
    return [at(SECONDS if k == count else k / fps) for k in range(count + 1)]


def render(spec: Sequence[Any]) -> bytes:
    """The APNG for a spec: plays once, and its default image (what a client
    that does not animate shows) is the finished picture. 50 frames a second,
    fewer for a drawing too large for LINE to play."""

    for fps in (FPS, *FEWER_FPS):
        data = _apng(spec, fps)
        if len(data) <= MAX_BYTES:
            break
    return data


def _apng(spec: Sequence[Any], fps: int) -> bytes:
    drawn = frames(spec, fps)
    final = drawn[-1]
    palette = final.quantize(colors=COLOURS, method=Image.Quantize.MEDIANCUT)

    def flat(frame: Image.Image) -> Image.Image:
        return frame.quantize(palette=palette, dither=Image.Dither.NONE)

    kept = [flat(drawn[0])]
    durations = [round(1000 / fps)]
    for index, frame in enumerate(drawn[1:], start=1):
        converted = flat(frame)
        # Whole milliseconds that still add up: 17, 16, 17 at 60 a second.
        duration = round((index + 1) * 1000 / fps) - round(index * 1000 / fps)
        if converted.tobytes() == kept[-1].tobytes():
            durations[-1] += duration
        else:
            kept.append(converted)
            durations.append(duration)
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


# One drawing of an image at a time: LINE asks while it is still being drawn
# ahead, and a second drawing would only slow both (r174: up to about a second
# on the Pi at 50 frames a second).
_DRAWING: dict[str, threading.Lock] = {}
_DRAWING_GUARD = threading.Lock()


def cached(folder: Path, token: str, spec: Sequence[Any]) -> bytes:
    """The drawn image, from the Pi's copy when there is one."""

    name = hashlib.sha256(f"{ART_VERSION}:{token}".encode()).hexdigest()[:40] + ".png"
    path = folder / name
    try:
        return path.read_bytes()
    except OSError:
        pass
    with _DRAWING_GUARD:
        lock = _DRAWING.setdefault(name, threading.Lock())
    try:
        with lock:
            try:
                return path.read_bytes()  # drawn while we waited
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
    finally:
        with _DRAWING_GUARD:
            _DRAWING.pop(name, None)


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
        return f"{self.base_url}/art/{token}?v={ART_VERSION}", width, height

    def draw_ahead(self, folder: Path) -> None:
        """Draw every image named so far into the Pi's copies."""

        for token, spec in self.named:
            try:
                cached(folder, token, spec)
            except Exception:  # noqa: BLE001 - the route draws it on request instead
                continue


