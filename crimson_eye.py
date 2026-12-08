"""Run Crimson Eye, a real-time crimson ASCII eye rendered with OpenCV."""

from bisect import bisect_right
from contextlib import contextmanager
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import sys
import time

import cv2
import numpy as np

from python_globe import Globe, WIDTH, HEIGHT
from python_scene import Scene

TITLE = "Crimson Eye"
FRAME_INTERVAL = 1 / 60


@contextmanager
def frame_waiter():
    # Python 3.10 on Windows can round a 4 ms sleep up to a full 15.6 ms
    # scheduler tick. Newer Pythons use a high-resolution waitable timer.
    if sys.platform != "win32" or sys.version_info >= (3, 11):
        yield time.sleep
        return
    import ctypes as ct
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateWaitableTimerExW
    create.argtypes = (ct.c_void_p, ct.c_wchar_p, ct.c_uint32, ct.c_uint32)
    create.restype = ct.c_void_p
    # CREATE_WAITABLE_TIMER_HIGH_RESOLUTION; SYNCHRONIZE | TIMER_MODIFY_STATE.
    handle = create(None, None, 2, 0x100002)
    if not handle:
        yield time.sleep
        return
    timer = ct.c_void_p(handle)

    def wait(seconds):
        # Relative deadlines are negative and expressed in 100-nanosecond units.
        due = ct.c_int64(-max(1, round(seconds * 10_000_000)))
        if kernel.SetWaitableTimer(timer, ct.byref(due), 0, None, None, False):
            kernel.WaitForSingleObject(timer, 0xFFFFFFFF)
        else:
            time.sleep(seconds)

    try:
        yield wait
    finally:
        kernel.CloseHandle(timer)


class ReferenceTrack:
    def __init__(self):
        path = Path(__file__).resolve().parent / "assets" / "reference-motion.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        samples = np.asarray(data)
        self.times = samples[:, 0]
        self.poses = samples[:, 1:]
        rates = np.diff(self.poses, axis=0) / np.diff(self.times)[:, None]
        # The final pose repeats the first. Shared endpoint speeds keep the loop
        # continuous, and zero tangents at reversals preserve each blink peak.
        left = np.vstack((rates[-1], rates))
        right = np.vstack((rates, rates[0]))
        self.tangents = np.zeros_like(self.poses)
        np.divide(2 * left * right, left + right, out=self.tangents, where=left * right > 0)

    def sample(self, elapsed):
        t = elapsed % self.times[-1]
        i = bisect_right(self.times, t) - 1
        span = self.times[i + 1] - self.times[i]
        u = (t - self.times[i]) / span
        delta = self.poses[i + 1] - self.poses[i]
        start = span * self.tangents[i]
        end = span * self.tangents[i + 1]
        quadratic = 3 * delta - 2 * start - end
        cubic = start + end - 2 * delta
        pose = self.poses[i] + u * (start + u * (quadratic + u * cubic))
        speed = (start + u * (2 * quadratic + 3 * u * cubic)) / span
        return pose, speed


@dataclass
class Axis:
    value: float
    speed: float = 0.0

    def follow(self, target, rate, dt):
        delta = self.value - target
        impulse = self.speed + rate * delta
        decay = math.exp(-rate * dt)
        self.value = target + (delta + impulse * dt) * decay
        self.speed = (self.speed - rate * impulse * dt) * decay

    def track(self, target, rate, dt):
        # Closed-form underdamped spring. A damping ratio of 0.80 produces
        # about 1.5% overshoot on a cursor jump, independent of sample rate.
        decay_rate = 0.80 * rate
        frequency = 0.60 * rate
        decay = math.exp(-decay_rate * dt)
        cosine = math.cos(frequency * dt)
        sine_term = math.sin(frequency * dt) / frequency
        offset = self.value - target
        self.value = target + decay * (offset * cosine + (self.speed + decay_rate * offset) * sine_term)
        self.speed = decay * (self.speed * cosine - (decay_rate * self.speed + rate * rate * offset) * sine_term)
        if abs(self.value) > 1:
            self.value = math.copysign(1.0, self.value)
            if self.speed * self.value > 0:
                self.speed = 0.0


class Movement:
    def __init__(self):
        self.x, self.y, self.pupil = Axis(-0.16), Axis(-0.05), Axis(0.96)
        self.elapsed = 0.0
        self.gaze = (self.x.value, self.y.value)
        self.next_fixation = 1.1
        self.pointer = self.gaze
        self.last_move = -math.inf
        self.attention = 0.0
        self.closure = 0.0
        self.last_blink = -math.inf
        self.next_blink = random.uniform(2.4, 4)
        self.closing, self.hold, self.opening = 0.09, 0.03, 0.2
        self.depth = 1.0
        self.queued = False
        self.burst_at = -math.inf
        self.gain = 1.0
        self.replay_start = 0.0
        self.replay = False
        self.track = ReferenceTrack()

    def toggle_replay(self):
        self.replay = not self.replay
        self.replay_start = self.elapsed

    def look(self, x, y):
        self.pointer = (max(-1, min(1, x)), max(-1, min(1, y)))
        self.last_move = self.elapsed

    def blink(self, manual=False):
        if self.elapsed - self.last_blink < self.closing + self.hold + self.opening:
            self.queued |= manual
            return
        self.queued = False
        self.last_blink = self.elapsed
        self.closing = random.uniform(0.075, 0.105)
        self.hold = random.uniform(0.021, 0.041)
        self.opening = random.uniform(0.155, 0.24)
        self.depth = 1 if manual or random.random() > 0.14 else random.uniform(0.76, 0.92)
        self.next_blink = self.elapsed + (random.uniform(0.54, 0.72) if random.random() < 0.11
                                          else random.uniform(2.7, 6.6))

    def burst(self, gain=1.0):
        self.burst_at, self.gain = self.elapsed, gain

    @property
    def interference(self):
        age = self.elapsed - self.burst_at
        if age >= 0.85:
            return 0.0
        envelope = min(1, 0.72 + age * 6) * min(1, (0.85 - age) / 0.38)
        return self.gain * envelope * (0.86 + 0.14 * math.cos(age * 19))

    def _reference(self):
        pose, speed = self.track.sample(self.elapsed - self.replay_start)
        self.x.value, self.y.value, self.pupil.value, self.closure = pose
        self.x.speed, self.y.speed = speed[:2]

    def _interactive(self, dt):
        t = self.elapsed
        if t >= self.next_fixation:
            if random.random() < 0.45:
                self.gaze = (max(-0.8, min(0.8, self.gaze[0] + random.uniform(-0.08, 0.08))),
                             max(-0.65, min(0.65, self.gaze[1] + random.uniform(-0.055, 0.055))))
            else:
                self.gaze = (random.triangular(-0.92, 0.92, 0), random.triangular(-0.57, 0.57, 0))
            self.next_fixation = t + random.uniform(0.48, 2.65)
        if self.queued or t >= self.next_blink:
            self.blink(self.queued)
        tracking = t - self.last_move < 3
        self.attention += (float(tracking) - self.attention) * -math.expm1(-dt * (23 if tracking else 1.45))
        a = self.attention
        idle_x = self.gaze[0] + 0.009 * math.sin(t * 1.8) + 0.004 * math.sin(t * 4.7)
        idle_y = self.gaze[1] + 0.007 * math.sin(t * 1.17 + 2.1) + 0.003 * math.sin(t * 3.6)
        px, py = self.pointer
        if tracking:
            # Fixational drift emerges as the gaze settles. The target remains
            # anchored through a rapid sweep or at the edge of its angular range.
            rest = 1 - math.exp(-6 * max(0.0, t - self.last_move - 0.14))
            dx = 0.0055 * math.sin(2.3 * t + 0.7) + 0.0025 * math.sin(5.1 * t)
            dy = 0.0048 * math.sin(1.7 * t + 1.9) + 0.0028 * math.sin(4.3 * t + 0.3)
            px += dx * rest * (1 - abs(px))
            py += dy * rest * (1 - abs(py))
            self.x.track(idle_x * (1 - a) + px * a, 24 + 6 * a, dt)
            self.y.track(idle_y * (1 - a) + py * a, 23 + 7 * a, dt)
        else:
            self.x.follow(idle_x * (1 - a) + px * a, 24 + 6 * a, dt)
            self.y.follow(idle_y * (1 - a) + py * a, 23 + 7 * a, dt)

        age = t - self.last_blink
        if age < self.closing:
            lid = age / self.closing
        else:
            lid = max(0, min(1, 1 - (age - self.closing - self.hold) / self.opening))
        rest = 0.014 + 0.065 * max(0, self.y.value) + 0.009 * math.sin(t * 1.05)
        self.closure = rest + (1 - rest) * self.depth * lid * lid * (3 - 2 * lid)
        pulse = 0.045 * math.sin(1.22 * t) + 0.021 * math.sin(2.06 * t + 1.4)
        reflex = 0.09 * math.sin(math.pi * age / 1.1) if age < 1.1 else 0
        self.pupil.follow(0.96 - 0.10 * a + pulse - reflex, 5.4, dt)

    def update(self, dt):
        self.elapsed += dt
        if self.replay:
            self._reference()
        else:
            self._interactive(dt)
        if math.hypot(self.x.speed, self.y.speed) > 2.8 and self.elapsed - self.burst_at > 1.9:
            self.burst(0.95)


def play(wait):
    motion = Movement()
    globe, scene = Globe(), Scene()
    paused = False

    def on_mouse(event, x, y, flags, userdata):
        if paused or motion.replay:
            return
        if event in (cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONDOWN):
            motion.look(2 * x / WIDTH - 1, 2 * y / HEIGHT - 1)
        if event == cv2.EVENT_LBUTTONDOWN:
            motion.blink(manual=True)

    def draw():
        ball = globe.render(motion.x.value, motion.y.value, motion.pupil.value, motion.elapsed)
        frame = scene.compose(ball, motion.closure, motion.y.value, motion.elapsed, motion.interference)
        cv2.imshow(TITLE, frame)

    cv2.namedWindow(TITLE, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    try:
        cv2.resizeWindow(TITLE, WIDTH, HEIGHT)
        motion.update(0)
        draw()
        cv2.setMouseCallback(TITLE, on_mouse)
        print("Crimson Eye   R: reference/live   G: glitch   Space: pause   Esc: close", flush=True)
        previous = time.perf_counter()
        deadline = previous
        while True:
            key = cv2.pollKey() & 0xFF
            if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == 32:
                paused = not paused
            elif not paused and key in (ord("r"), ord("R")):
                motion.toggle_replay()
            elif not paused and key in (ord("g"), ord("G")):
                motion.burst()
            now = time.perf_counter()
            if not paused:
                motion.update(min(now - previous, 0.075))
                draw()
            previous = now
            # Pace presentation against one monotonic clock. Variations in rendering
            # time do not accumulate as drift over the course of a motion sequence.
            deadline = max(deadline + FRAME_INTERVAL, time.perf_counter())
            remaining = deadline - time.perf_counter()
            if remaining > 0:
                wait(remaining)
    finally:
        cv2.destroyAllWindows()


def run():
    with frame_waiter() as wait:
        play(wait)


if __name__ == "__main__":
    run()
