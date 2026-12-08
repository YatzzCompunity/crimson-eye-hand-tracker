"""Photographic lids and layered CRT interference for the native crimson eye."""
from math import cos, pi, sin
from pathlib import Path

import cv2
import numpy as np

from python_globe import HEIGHT, WIDTH


SOURCE_WIDTH, SOURCE_HEIGHT = 560, 356


def _load_texture(name, mode):
    path = Path(__file__).resolve().parent / "assets" / name
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), mode)
    if image is None or image.shape[:2] != (SOURCE_HEIGHT, SOURCE_WIDTH):
        raise ValueError(f"Expected a {SOURCE_WIDTH} by {SOURCE_HEIGHT} texture at {path}")
    return image


def _enlarge(image):
    """Recover contrast around the photographed glyph edges at display resolution."""
    full = cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_LANCZOS4)
    soft = cv2.GaussianBlur(full, (0, 0), 1.2)
    sharp = cv2.addWeighted(full, 1.30, soft, -0.30, 0)
    levels = np.arange(256, dtype=np.float32) / 255
    curves = [(levels ** exponent * gain).clip(0, 255).astype(np.uint8)
              for exponent, gain in [(1.015, 252), (1.025, 246), (0.976, 259)]]
    return cv2.merge([cv2.LUT(ch, curve) for ch, curve in zip(cv2.split(sharp), curves)])


def _glyph_field():
    """Prepare a seamless drifting field with clusters of crimson and icy phosphor."""
    rng = np.random.default_rng(28)
    letters = [
        ["010", "101", "111", "101", "101"], ["111", "100", "110", "100", "111"],
        ["101", "111", "101", "101", "101"], ["010", "110", "010", "010", "111"],
        ["111", "001", "111", "100", "111"], ["010", "111", "010", "111", "010"],
        ["000", "001", "010", "100", "000"], ["000", "010", "000", "010", "000"],
        ["000", "000", "000", "000", "010"], ["000", "000", "111", "000", "000"],
    ]
    atlas = np.array([[[int(k) for k in row] for row in letter] for letter in letters], np.uint8)
    rows, cols = 64, 144
    cloud = cv2.resize(rng.random((10, 18), dtype=np.float32), (cols, rows),
                       interpolation=cv2.INTER_CUBIC)
    ink = np.clip((cloud - 0.20) * 1.48, 0, 1) ** 1.55
    ink *= rng.uniform(0.26, 1, (rows, cols))
    marks = np.zeros((rows, cols, 6, 4), np.float32)
    marks[:, :, :5, :3] = atlas[rng.integers(len(atlas), size=(rows, cols))]
    marks *= ink[:, :, None, None]
    plane = marks.transpose(0, 2, 1, 3).reshape(rows * 6, cols * 4)
    sparks = cv2.resize(np.clip(ink - 0.54, 0, 1), (cols * 4, rows * 6),
                        interpolation=cv2.INTER_NEAREST) * plane
    field = cv2.merge(((plane * 20 + sparks * 130).astype(np.uint8),
                       (plane * 6 + sparks * 105).astype(np.uint8),
                       (plane * 106 + sparks * 60).astype(np.uint8)))
    field = cv2.resize(field, (round(WIDTH * 576 / 560), round(HEIGHT * 384 / 356)),
                       interpolation=cv2.INTER_CUBIC)
    return np.tile(field, (2, 2, 1))


class Scene:
    """Composite a native-size BGR globe with curved lids and moving skin effects."""

    def __init__(self):
        source = _load_texture("eye-rim.png", cv2.IMREAD_UNCHANGED)
        if source.ndim != 3 or source.shape[2] != 4:
            raise ValueError("eye-rim.png needs its transparent eye opening")
        self.rim = _enlarge(cv2.cvtColor(source, cv2.COLOR_BGRA2BGR))
        self.closed = _enlarge(_load_texture("eye-closed.png", cv2.IMREAD_COLOR))
        alpha = cv2.resize(source[:, :, 3], (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
        self.skin = np.ascontiguousarray(alpha > 127, dtype=np.uint8)
        self.field = _glyph_field()
        self.scale = HEIGHT / SOURCE_HEIGHT
        self.pad = round(110 * self.scale)
        self.extended = cv2.copyMakeBorder(self.closed, self.pad, self.pad, 0, 0,
                                           cv2.BORDER_REPLICATE)

        opening = self.skin == 0
        visible = np.flatnonzero(opening.any(axis=0))
        self.x = visible.astype(np.int32)
        upper = np.argmax(opening[:, visible], axis=0).astype(np.float32) - 0.5
        lower = HEIGHT - np.argmax(opening[::-1, visible], axis=0).astype(np.float32) - 0.5
        self.top = cv2.GaussianBlur(upper[None, :], (9, 1), 2).ravel()
        self.bottom = cv2.GaussianBlur(lower[None, :], (9, 1), 2).ravel()
        self.depth = self.bottom - self.top
        # A thick upper lash line and narrower lower fold taper into the corners.
        span = np.clip(self.depth / self.depth.max(), 0, 1)
        self.lid_widths = (4 + 23 * span**0.7, 3 + 13 * span**0.8)
        self.lid_gain = np.empty((HEIGHT // 2, WIDTH // 2), np.uint8)
        self.lid_samples = np.r_[np.arange(0, self.x.size - 1, 7), self.x.size - 1]
        self.ribbon = np.empty((2 * self.lid_samples.size, 2), np.int32)
        xs = self.x[self.lid_samples] * 8  # half-size mask, 4-bit subpixel coordinates
        self.ribbon[:, 0] = np.r_[xs, xs[::-1]]
        self.corner_shadows = self._corner_shadows()
        self.seam = self.top + self.depth * (0.55 + 0.08 * self.x / WIDTH)
        seam_full = np.interp(np.arange(WIDTH), self.x, self.seam)
        self.upper_region = (np.arange(HEIGHT)[:, None] < seam_full).astype(np.uint8)
        self.open_plate = self._plate(0)
        self.gap = np.empty((HEIGHT, WIDTH), np.uint8)
        count = self.x.size
        self.outline = np.empty((count * 2, 2), np.int32)
        self.outline[:count, 0] = self.x * 16
        self.outline[count:, 0] = self.x[::-1] * 16

    def _corner_shadows(self):
        """Bake the socket's penumbra into two small gain maps in lid coordinates."""
        columns = np.arange(WIDTH)
        rows = np.arange(HEIGHT)[:, None]
        top = np.interp(columns, self.x, self.top)
        bottom = np.interp(columns, self.x, self.bottom)
        # The shadow pools in the narrow ends of the opening and falls off
        # across the nearby lid. It stays fixed as the globe turns underneath.
        outside = np.maximum(0, np.maximum(top - rows, rows - bottom))
        falloff = np.maximum(0, 1 - (outside / (40 * self.scale)) ** 2) ** 2
        reach = 0.32 * (self.x[-1] - self.x[0])
        patches = []
        for tip in (self.x[0], self.x[-1]):
            u = np.clip(1 - np.abs(columns - tip) / reach, 0, 1)
            density = falloff * (u * u * (3 - 2 * u))
            y, x = np.nonzero(density > 1 / 512)
            region = np.s_[y.min():y.max()+1, x.min():x.max()+1]
            # Preserve a trace of burgundy in the darkest part of each corner.
            gains = 1 - density[region][:, :, None] * np.array([0.75, 0.81, 0.69])
            patches.append((region, np.rint(255 * gains).astype(np.uint8)))
        return patches

    def _plate(self, shut):
        # Slide the native texels as intact leaves. Cropped views avoid a pair of
        # full-frame affine warps; the globe hides their common seam until closure.
        if shut >= 1:
            return self.closed.copy()
        upper_y = self.pad + round(108 * self.scale * (1 - shut))
        lower_y = self.pad - round(76 * self.scale * (1 - shut))
        plate = self.extended[lower_y:lower_y + HEIGHT].copy()
        cv2.copyTo(self.extended[upper_y:upper_y + HEIGHT], self.upper_region, plate)
        fade = shut * shut * (3 - 2 * shut)
        skin = self.rim if fade < 0.002 else cv2.addWeighted(self.rim, 1 - fade, plate, fade, 0)
        cv2.copyTo(skin, self.skin, plate)
        return plate

    def _lids(self, globe, shut, gaze):
        if shut >= 1:
            return self.closed.copy()
        plate = self.open_plate.copy() if shut < 0.001 else self._plate(shut)
        rest_top = self.top + self.depth * (0.055 * max(gaze, 0))
        rest_bottom = self.bottom - self.depth * (0.025 * max(-gaze, 0))
        upper = rest_top + (self.seam - rest_top) * shut
        lower = rest_bottom + (self.seam - rest_bottom) * shut
        count = self.x.size
        self.outline[:count, 1] = np.rint(upper * 16)
        self.outline[count:, 1] = np.rint(lower[::-1] * 16)
        self.gap.fill(0)
        cv2.fillPoly(self.gap, [self.outline], 255, shift=4)
        cv2.copyTo(globe, self.gap, plate)
        # Grade the photographed texture itself. The darkest part sits just
        # outside the aperture, feathering both into the skin and onto the eye.
        self.lid_gain.fill(255)
        sample = self.lid_samples
        for edge, width, inward in zip((upper, lower), self.lid_widths, (1, -1)):
            w = width[sample]
            center = edge[sample] - inward * .10 * w
            for reach in (1.6, 1.35, 1.16, 1.0, .85, .7, .55, .40, .22):
                density = np.exp(-reach**2.5) * (1 - shut**6)
                self.ribbon[:sample.size, 1] = np.rint(8 * (center - reach * w))
                self.ribbon[sample.size:, 1] = np.rint(8 * (center + reach * w))[::-1]
                cv2.fillPoly(self.lid_gain, [self.ribbon], round(255 * (1 - .97 * density)), shift=4)
        gain = cv2.resize(cv2.GaussianBlur(self.lid_gain, (7, 7), 1.6), (WIDTH, HEIGHT))
        cv2.multiply(plate, cv2.merge((gain, gain, gain)), dst=plate, scale=1 / 255)
        return plate

    def _drift(self, frame, t):
        h, w = self.field.shape[0] // 2, self.field.shape[1] // 2
        x = round((21 * t + 7 * sin(t * 0.8)) * self.scale) % w
        y = round((10 * t + 6 * cos(t * 0.64)) * self.scale) % h
        crop = self.field[y:y + HEIGHT, x:x + WIDTH]
        cv2.add(frame, crop, dst=frame, mask=self.skin)
        return crop

    def _interference(self, frame, crop, t, pulse):
        # A broad ribbon sweeps steadily across the glyphs. Briefer opposing
        # ribbons create jump cuts and afterimages when the gaze or G triggers a burst.
        sweep = (t * 0.23 + 0.08 * sin(t * 1.7)) % 1
        tick = int(t * 23)
        band_count = 4 + int(5 * pulse)
        for i in range(band_count):
            if i < 4:
                phase = (sweep * (1 if i % 2 == 0 else -0.73) + i * 0.269) % 1
            else:
                phase = ((tick * 0.373) + 0.191 * i + sin(i * 1.4)) % 1
            thickness = round(self.scale * ((14 if i == 0 else 4 + (i * 3) % 9) + 8 * pulse))
            y = round(phase * (HEIGHT + thickness)) - thickness
            lo, hi = max(0, y), min(HEIGHT, y + thickness)
            if lo >= hi:
                continue
            band = frame[lo:hi]
            skin = self.skin[lo:hi]
            sign = 1 if i % 2 == 0 else -1
            echo = sign * round(self.scale * (2.5 + 1.4 * sin(t * 4 + i) + 8.5 * pulse))
            tear = sign * round(self.scale * (2 + 4 * sin(t * 3.3 + i) + 23 * pulse))
            blue, green, red = cv2.split(band)
            shifted = cv2.merge((np.roll(blue, tear - echo, 1),
                                 np.roll(green, tear - echo, 1),
                                 np.roll(red, tear + echo, 1)))
            signal = cv2.addWeighted(band, 0.22, shifted, 0.94, 0)
            # Luminous text remains visible in parts of the skin that are nearly black.
            carrier = np.roll(crop[lo:hi], -2 * tear, axis=1)
            phosphor = cv2.extractChannel(carrier, 2)
            if i % 3 == 1:
                carrier = cv2.merge((phosphor, phosphor, cv2.extractChannel(carrier, 0)))
            signal = cv2.addWeighted(signal, 1, carrier, 0.72 + 0.7 * pulse, 0)
            if pulse > 0.25:
                band[:] = signal
            else:
                cv2.copyTo(signal, skin, band)

        if pulse > 0.32:
            # Split the full image for a few frames so the pupil, glint and
            # limbal ring carry the same red/cyan double exposure as the skin.
            separation = round((4 + 12 * pulse) * (1 if tick % 5 < 3 else -1))
            blue, green, red = cv2.split(frame)
            echo = cv2.merge((np.roll(blue, -separation, 1),
                              np.roll(green, -separation // 2, 1),
                              np.roll(red, separation, 1)))
            mix = min(.90, (pulse - .32) * 1.6)
            cv2.addWeighted(frame, 1 - mix, echo, mix, 0, dst=frame)

    def compose(self, globe_bgr, closure, gaze_y, time_seconds, glitch=0.0):
        """Return a new frame. Closure and glitch range from 0 to 1, gaze from -1 to 1."""
        if globe_bgr.shape != (HEIGHT, WIDTH, 3) or globe_bgr.dtype != np.uint8:
            raise ValueError(f"Expected a {WIDTH} by {HEIGHT} uint8 BGR image")
        t = float(time_seconds)
        shut = min(1.0, max(0.0, closure))
        frame = self._lids(globe_bgr, shut, min(1.0, max(-1.0, gaze_y)))
        crop = self._drift(frame, t)
        phase = t % 2.83
        burst = max(0.0, 1 - abs(phase - 1.21) / 0.32,
                    0.90 * (1 - abs(phase - 1.70) / 0.16))
        ambient = 0.13 + 0.08 * sin(t * 2 * pi * 0.37)
        self._interference(frame, crop, t, max(ambient, burst, min(1, glitch)))
        for region, gain in self.corner_shadows:
            corner = frame[region]
            cv2.multiply(corner, gain, dst=corner, scale=1 / 255)
        # Draw the signature after the interference so it stays legible through glitches.
        label = "noah.tech"
        font, scale = cv2.FONT_HERSHEY_SIMPLEX, 0.55
        (width, height), _ = cv2.getTextSize(label, font, scale, 1)
        origin = (frame.shape[1] - 18 - width, 18 + height)
        cv2.putText(frame, label, origin, font, scale, (22, 22, 22), 3, cv2.LINE_AA)
        cv2.putText(frame, label, origin, font, scale, (195, 195, 195), 1, cv2.LINE_AA)
        return frame
