"""A spherical ASCII eyeball rendered with NumPy and OpenCV."""

import math

import cv2
import numpy as np


WIDTH, HEIGHT = 1120, 712
TILE_W, TILE_H = 5, 8
COLS, ROWS = WIDTH // TILE_W, HEIGHT // TILE_H
GLOBE_RADIUS = 0.505  # fraction of the image width
IRIS_RADIUS = 0.279 / GLOBE_RADIUS
LIMBUS_Z = math.sqrt(1 - IRIS_RADIUS**2)
CORNEA_RADIUS = 0.72
CORNEA_Z = LIMBUS_Z - math.sqrt(CORNEA_RADIUS**2 - IRIS_RADIUS**2)


def smoothstep(low, high, value):
    t = np.clip((value - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def make_iris(rng):
    """Build a polar fiber texture whose inner edge follows the moving pupil."""
    theta = np.arange(512, dtype=np.float32)[None, :] * (math.tau / 512)
    u = np.linspace(0, 1, 128, dtype=np.float32)[:, None]
    # A bundle carries a translucent wash and several finer strands. Sister
    # strands diverge around crypts, fade at different depths and sometimes
    # split again. All irregularity lives on the iris and rotates with it.
    pigment = np.full((128, 512), 0.08, np.float32)
    grooves = np.zeros_like(pigment)
    for _ in range(42):
        origin, phase = rng.uniform(0, math.tau, 2)
        length = rng.uniform(0.35, 1.18)
        bend = rng.uniform(-0.18, 0.18)
        axis = origin + bend * u + 0.018 * np.sin(8 * u + phase)
        d = (theta - axis + math.pi) % math.tau - math.pi
        width = rng.uniform(0.018, 0.078)
        wash = np.exp(-0.5 * (d / width)**2) * (1 - smoothstep(length * 0.45, length, u))
        pigment += wash * rng.uniform(0.19, 0.44)
        for _ in range(rng.integers(3, 8)):
            fork = rng.uniform(-0.075, 0.075)
            path = rng.normal(0, width * 0.56) + fork * u**1.4
            path += 0.009 * np.sin(rng.uniform(5, 12) * u + phase)
            taper = rng.uniform(0.006, 0.021) * (1.1 - 0.58 * u)
            tip = length * rng.uniform(0.65, 1.17)
            strand = np.exp(-0.5 * ((d - path) / taper)**2) * (1 - smoothstep(tip * .65, tip, u))
            pigment += strand * rng.uniform(.28, .77)
            grooves += strand * rng.uniform(.12, .44)
    grain = np.sin(theta * 119 + 2.7 * np.sin(theta * 19 + u * 6) + u * 5)
    collar = .33 + .053 * np.sin(7 * theta) + .026 * np.sin(21 * theta + 1.1)
    pits = np.exp(-((u - collar) / .048)**2) * np.maximum(0, np.sin(31 * theta + 2 * np.sin(9 * theta)))**2
    pigment = 1 - np.exp(-1.5 * pigment - .12 * (1 + grain) * (1 - u))
    relief = 1.07 - .48 * np.tanh(grooves) - .32 * pits + .065 * grain
    # Small pigment flecks and broken crypts sit between the fibers.
    for _ in range(17):
        center, radius = rng.uniform(0, math.tau), rng.uniform(.18, .92)
        offset = (theta - center + math.pi) % math.tau - math.pi
        fleck = np.exp(-((offset / rng.uniform(.011, .036))**2
                         + ((u - radius) / rng.uniform(.015, .041))**2))
        relief *= 1 - .48 * fleck
        pigment += .23 * fleck
    return np.stack((np.clip(pigment, 0, 1), relief), axis=-1).astype(np.float32)


def make_vessels(rng):
    """Grow tapering, curved vascular trees in the rotated globe's surface coordinates."""
    height, width = 768, 1536
    core = np.zeros((height, width), np.uint8)

    def grow(origin, heading, length, diameter, strength, depth):
        count = max(9, round(length / 3))
        t = np.linspace(0, 1, count)
        # Smoothly varying curvature keeps the tangent continuous both along a
        # trunk and at a fork. Each branch has its own wavelengths and bend.
        p, q = rng.uniform(0, math.tau, 2)
        slow = np.sin(p + t * rng.uniform(4.5, 12)) - math.sin(p)
        fast = np.sin(q + t * rng.uniform(15, 28)) - math.sin(q)
        angles = heading + rng.uniform(-0.65, 0.65) * t + 0.30 * slow + 0.095 * fast
        tangents = np.column_stack((np.sin(angles), -np.cos(angles)))
        path = np.empty_like(tangents)
        path[0] = origin
        path[1:] = origin + np.cumsum((tangents[:-1] + tangents[1:]) * (length / (2 * (count - 1))), axis=0)
        normal = np.column_stack((-tangents[:, 1], tangents[:, 0]))
        radius = diameter * 0.5 * (1 - t)**0.67 * (1 + 0.07 * np.sin(p + 13 * t))
        side = normal * radius[:, None]
        polygon = np.vstack((path + side, (path - side)[::-1]))
        for offset in (-width, 0, width):
            if polygon[:, 0].max() + offset < 0 or polygon[:, 0].min() + offset >= width:
                continue
            fixed = np.rint((polygon + (offset, 0)) * 16).astype(np.int32)
            cv2.fillPoly(core, [fixed], round(strength), cv2.LINE_AA, shift=4)
        if not depth:
            return
        # Unequal daughter diameters and departure angles avoid repeated forks.
        positions = [rng.uniform(0.24, 0.46), rng.uniform(0.58, 0.76)]
        if depth == 1 and rng.random() < 0.64:
            positions.pop()
        sign = rng.choice((-1, 1))
        for pos in positions:
            i = round(pos * (count - 1))
            grow(path[i], angles[i] + sign * rng.uniform(0.35, 0.92),
                 length * rng.uniform(0.28, 0.54), 2 * radius[i] * rng.uniform(0.49, 0.74),
                 strength * rng.uniform(0.65, 0.88), depth - 1)
            sign = -sign

    for i in range(30):
        y = rng.uniform(0.55, 0.70) * height
        x = (i + rng.uniform(0.08, 0.92)) * width / 30
        root = rng.uniform(2.8, 5.3) if i % 3 else rng.uniform(4.9, 6.7)
        grow((x, y), rng.uniform(-0.45, 0.45), y - rng.uniform(0.035, 0.14) * height,
             root * 1.22, rng.uniform(207, 255), 3)

    # Translucent tissue softens the edges and spreads a little color around
    # the deeper trunks. Pad in longitude so the texture remains seamless.
    wrapped = np.pad(core, ((0, 0), (12, 12)), mode="wrap")
    surface = cv2.GaussianBlur(wrapped, (5, 5), 0.68)
    blush = cv2.GaussianBlur(wrapped, (23, 23), 3.5)
    return cv2.addWeighted(surface, 0.80, blush, 0.39, 0)[:, 12:-12].copy()


def make_tiles():
    """Cache pixel-aligned 5 × 7 type with one extra scanline of leading."""
    # Five bits per scanline, most significant bit at the left.
    shapes = {
        "@": (14, 17, 23, 21, 23, 16, 15),
        "8": (14, 17, 17, 14, 17, 17, 14),
        "&": (12, 18, 20, 8, 21, 18, 13),
        "A": (4, 10, 17, 31, 17, 17, 17),
        "W": (17, 17, 17, 21, 21, 21, 10),
        "#": (10, 10, 31, 10, 31, 10, 10),
        "%": (25, 26, 2, 4, 8, 11, 19),
        "M": (17, 27, 21, 21, 17, 17, 17),
    }
    bits = np.array([(*lines, 0) for lines in shapes.values()], dtype=np.uint8)
    coverage = ((bits[:, :, None] >> np.arange(4, -1, -1)) & 1).astype(np.float32)
    # Preserve a hard stroke core and a faint right-hand ink bleed.
    coverage[:, :, 1:] = np.maximum(coverage[:, :, 1:], coverage[:, :, :-1] * 0.23)
    # Axes are shade, tint, glyph, tile row, tile column, BGR.
    value = np.linspace(0, 1, 48, dtype=np.float32)[:, None, None, None, None, None]
    ink = np.linspace(0, 1, 24, dtype=np.float32)[None, :, None, None, None, None]
    gain = value * (0.15 + 0.85 * coverage[None, None, :, :, :, None])
    # An ink ramp passes through dusty rose, vermilion and deep carmine.
    # Thickness and local illumination also modulate the value of each strand.
    stops = [0, .22, .48, .72, 1]
    palette = np.array([[223, 246, 252], [163, 181, 246], [93, 86, 235],
                        [47, 35, 229], [48, 7, 178]], dtype=np.float32)
    colors = np.stack([np.interp(ink.ravel(), stops, channel) for channel in palette.T], axis=-1)
    colors = colors.reshape(1, 24, 1, 1, 1, 3)
    return np.uint8(np.minimum(255, np.array([5, 2, 5]) + gain * colors))


class Globe:
    """Render native 1120 × 712 BGR frames, with gaze coordinates in [-1, 1]."""

    def __init__(self):
        rng = np.random.default_rng(731)
        self.tiles = make_tiles()
        self.fibers = make_iris(rng)
        self.vessels = make_vessels(rng)
        self.glyph = rng.integers(0, 8, (ROWS, COLS), dtype=np.uint8)
        self.grain = rng.uniform(-0.06, 0.075, (ROWS, COLS)).astype(np.float32)
        theta = np.arange(512, dtype=np.float32) * (math.tau / 512)
        self.limb_shape = 1 + .014 * np.sin(3 * theta + .4) + .012 * np.sin(7 * theta) + .006 * np.sin(13 * theta)
        self.pupil_shape = 1 + .045 * np.cos(theta + .3) + .023 * np.sin(theta * 3) + 0.024 * np.sin(theta * 5 - 0.6) + 0.010 * np.sin(theta * 11)

        # One parallel camera ray per glyph. The front intersection with the
        # unit sphere is its surface normal. Camera and lighting stay fixed.
        row, col = np.indices((ROWS, COLS), dtype=np.float32)
        self.x = ((col + 0.5) / COLS - 0.5) / GLOBE_RADIUS
        self.y = ((row + 0.5) / ROWS - 0.5) * (HEIGHT / WIDTH) / GLOBE_RADIUS
        root = 1 - self.x**2 - self.y**2
        self.on_globe = root >= 0
        self.z = np.sqrt(np.maximum(0, root))
        diffuse = np.maximum(0, -0.35 * self.x - 0.41 * self.y + 0.84 * self.z)
        self.light = 0.16 + 0.63 * diffuse + 0.35 * self.z
        # In the filmed window the socket shades both corners, even when the
        # iris turns away. Leave the center illuminated as the eye moves.
        corner_shadow = smoothstep(0.55, 0.93, np.abs(self.x))
        self.light *= 1 - 0.90 * corner_shadow

    def render(self, gaze_x, gaze_y, pupil, time_seconds):
        """Project the rotating globe and its raised, glossy cornea into a new BGR image."""
        fx = float(np.clip(gaze_x, -1, 1)) * 0.285 / GLOBE_RADIUS
        fy = float(np.clip(gaze_y, -1, 1)) * 0.32 * (HEIGHT / WIDTH) / GLOBE_RADIUS
        fz = math.sqrt(1 - fx * fx - fy * fy)
        horizontal = math.hypot(fx, fz)
        rx, rz = fz / horizontal, -fx / horizontal
        # Inverse-rotate each hit into the eye's local coordinate system.
        x, y, z = self.x, self.y, self.z
        ox = x * rx + z * rz
        oy = x * (fy * rz) + y * horizontal - z * (fy * rx)
        oz = np.clip(x * fx + y * fy + z * fz, -1, 1)
        turn = np.arctan2(oy, ox) / math.tau + 0.5
        angle = np.minimum((turn * 512).astype(np.intp), 511)
        ink = 0.025 + 0.62 * (1 - z)**2
        tone = self.light * 0.99

        # Integrate both sides of a silhouette across the width of a glyph.
        # The pupil and outer ring can now advance by fractions of a cell.
        iris = (oz >= LIMBUS_Z - 0.025) & self.on_globe
        r = np.sqrt(np.maximum(0, 1 - oz[iris]**2)) / IRIS_RADIUS
        a = angle[iris]
        r /= self.limb_shape[a]
        edge = float(np.clip(pupil, 0.35, 1.26)) * 0.47 * self.pupil_shape[a]
        fraction = np.clip((r - edge) / (1 - edge), 0, 1)
        detail = cv2.remap(self.fibers, (turn[iris] * 512)[:, None],
                           (fraction * 127)[:, None], cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_WRAP)[:, 0, :]
        fiber, relief = detail.T
        iris_tone = (1.08 - 0.07 * fiber) * self.light[iris] * relief
        iris_tone *= (0.78 + 0.22 * smoothstep(0, 0.12, fraction))
        iris_tone *= 1 - 0.97 * smoothstep(0.944, 0.981, r)
        pupil_coverage = 1 - smoothstep(edge - 0.014, edge + 0.014, r)
        iris_tone += (0.008 - iris_tone) * pupil_coverage
        fiber = fiber + (0.16 - fiber) * pupil_coverage
        coverage = 1 - smoothstep(0.991, 1.016, r)
        tone[iris] += (iris_tone - tone[iris]) * coverage
        ink[iris] += (fiber - ink[iris]) * coverage

        # Intersect the ray with the corneal cap as well. Its displaced center
        # makes the reflection slide relative to the dilating pupil.
        cx, cy = x - CORNEA_Z * fx, y - CORNEA_Z * fy
        cap_root = CORNEA_RADIUS**2 - cx**2 - cy**2
        cz = np.sqrt(np.maximum(0, cap_root))
        cap = (cap_root > 0) & (CORNEA_Z * fz + cz > z) & self.on_globe
        hx, hy, hz = cx[cap] / CORNEA_RADIUS, cy[cap] / CORNEA_RADIUS, cz[cap] / CORNEA_RADIUS
        key = np.clip(-0.115 * hx - 0.145 * hy + 0.98273 * hz, 0, 1)
        fill = np.clip(0.30 * hx + 0.14 * hy + 0.9436 * hz, 0, 1)
        reflection = np.minimum(1, key**480 * (0.95 + 0.015 * math.sin(1.7 * time_seconds))
                                + key**55 * 0.09 + fill**680 * 0.24)
        tone[cap] += (1 - tone[cap]) * reflection
        ink[cap] *= 1 - reflection
        tone += self.grain * np.minimum(1, tone * 2)
        tone[~self.on_globe] = 0

        shade = np.uint8(np.clip(tone * 47 + 0.5, 0, 47))
        tint = np.uint8(np.clip(ink * 23 + 0.5, 0, 23))
        tiles = self.tiles[shade, tint, self.glyph]
        frame = tiles.transpose(0, 2, 1, 3, 4).reshape(HEIGHT, WIDTH, 3)
        # Sample capillaries between character centers so a narrow branch can
        # cross an individual stroke. Its dye preserves the underlying glyph
        # luminance and moves with the sclera through the same inverse rotation.
        surface_size = (COLS * 2, ROWS * 3)
        vx = cv2.resize(ox, surface_size)
        vy = cv2.resize(oy, surface_size)
        vz = cv2.resize(oz, surface_size)
        np.clip(vz, -1, 1, out=vz)
        longitude = (np.arctan2(vy, vx) / math.tau + 0.5) * self.vessels.shape[1]
        polar = np.arccos(vz) * (self.vessels.shape[0] / math.pi)
        vessel = cv2.remap(self.vessels, longitude, polar, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        limb_angle = (longitude * (512 / self.vessels.shape[1])).astype(np.int32) % 512
        vessel[vz > np.sqrt(1 - (IRIS_RADIUS * self.limb_shape[limb_angle])**2)] = 0
        dye = cv2.merge((255 - cv2.convertScaleAbs(vessel, alpha=0.72),
                         255 - cv2.convertScaleAbs(vessel, alpha=0.90),
                         255 - cv2.convertScaleAbs(vessel, alpha=0.21)))
        cv2.multiply(frame, cv2.resize(dye, (WIDTH, HEIGHT)), dst=frame, scale=1 / 255)
        return frame
