"""Crimson Eye — hand-tracked edition (Python / OpenCV).

Mata ASCII 3D crimson dari repo liamk900/crimson-eye, tapi tatapannya
mengikuti TANGAN dari kamera (MediaPipe HandLandmarker), bukan kursor.

Perubahan dari crimson_eye.py asli (file aslinya tetap ada di folder ini):
  1. HandTracker (thread terpisah): baca webcam, perbaiki gambar gelap
     (koreksi gamma + CLAHE) supaya tangan tetap terdeteksi di ruangan
     gelap, lalu kirim posisi tangan ke Movement sebagai target tatapan.
  2. Gestur: cubit (ujung jempol + telunjuk nempel) = kedip,
     kepalan tangan = glitch.
  3. Pupil membesar saat tangan mendekat ke kamera.
  4. Mouse tetap jalan sebagai fallback kalau tangan tidak terdeteksi.
  5. HUD: status pelacakan + preview kecil kamera di pojok kanan bawah,
     jadi langsung kelihatan apakah tanganmu terdeteksi atau tidak.
  6. Tombol baru: H = hand tracking on/off, N = night mode (enhancement
     gelap maksimal).

Jalankan:  python crimson_eye_hand.py
  (saat pertama jalan, model tangan ~7,8 MB diunduh otomatis sekali saja)

Kredit: kode render (Globe, Scene, Movement, ReferenceTrack) adalah karya
asli liamk900 / noah.tech — https://github.com/liamk900/crimson-eye
File ini hanya menambah pelacakan tangan di atasnya.
"""

from bisect import bisect_right
from contextlib import contextmanager
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import random
import sys
import threading
import time
import urllib.request

import cv2
import numpy as np

from python_globe import Globe, WIDTH, HEIGHT
from python_scene import Scene

# MediaPipe menulis banyak log ke stderr; redam sebelum library-nya dimuat.
os.environ.setdefault("GLOG_minloglevel", "2")

TITLE = "Crimson Eye — Hand Tracker"
FRAME_INTERVAL = 1 / 60

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
MODEL_NAME = "hand_landmarker.task"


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
        # --- tambahan hand tracker: 0 = tangan jauh/hilang, 1 = tangan dekat.
        self.proximity = 0.0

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
        # --- tambahan hand tracker: pupil membesar saat tangan mendekat.
        self.pupil.follow(0.96 - 0.10 * a + pulse - reflex + 0.30 * self.proximity, 5.4, dt)

    def update(self, dt):
        self.elapsed += dt
        if self.replay:
            self._reference()
        else:
            self._interactive(dt)
        if math.hypot(self.x.speed, self.y.speed) > 2.8 and self.elapsed - self.burst_at > 1.9:
            self.burst(0.95)


# ---------------------------------------------------------------------------
# Pelacakan tangan (MediaPipe HandLandmarker) + tahan gelap
# ---------------------------------------------------------------------------

def enhance_for_dark(frame, night=False):
    """Angkat bayangan frame gelap sebelum dikasih ke MediaPipe.

    Triknya dua lapis:
      1. Koreksi gamma (gamma < 1) — mengangkat area gelap jauh lebih
         kuat daripada area terang, jadi tangan yang remang jadi kelihatan.
      2. CLAHE di channel L (LAB) — kontras lokal, supaya tepi telapak /
         jari tetap kebaca meski cahayanya tidak rata.
    Mengembalikan (frame_hasil, rata-rata_kecerahan_0-255).
    Di ruangan terang, gambar hampir tidak berubah.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mean = float(gray.mean())
    if night:
        gamma, clip = 0.40, 3.5
    elif mean < 45:
        gamma, clip = 0.45, 3.0
    elif mean < 80:
        gamma, clip = 0.55, 2.5
    elif mean < 120:
        gamma, clip = 0.70, 2.0
    else:
        gamma, clip = 1.0, 1.2
    if gamma != 1.0:
        lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)], dtype=np.uint8)
        frame = cv2.LUT(frame, lut)
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    lightness, a, b = cv2.split(lab)
    lightness = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(lightness)
    enhanced = cv2.cvtColor(cv2.merge((lightness, a, b)), cv2.COLOR_LAB2BGR)
    return enhanced, mean


def ensure_model():
    """Unduh hand_landmarker.task sekali saja kalau belum ada di folder script."""
    here = Path(__file__).resolve().parent
    path = here / MODEL_NAME
    if path.exists() and path.stat().st_size > 1_000_000:
        return path
    print(f"Mengunduh model tangan ({MODEL_NAME}, ~7,8 MB)...", flush=True)
    for attempt in range(1, 4):
        try:
            urllib.request.urlretrieve(MODEL_URL, path)
            if path.stat().st_size > 1_000_000:
                print("Model tangan siap.", flush=True)
                return path
        except Exception as exc:  # noqa: BLE001 - jaringan putus, coba lagi
            print(f"  percobaan {attempt} gagal: {exc}", flush=True)
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
            time.sleep(1)
    print("Gagal mengunduh model otomatis. Unduh manual dari:", flush=True)
    print("  " + MODEL_URL, flush=True)
    print(f"lalu letakkan file {MODEL_NAME} di folder yang sama dengan script ini.", flush=True)
    return None


class HandTracker(threading.Thread):
    """Baca webcam di thread sendiri supaya render mata tetap 60 FPS.

    Setiap frame: cerminkan (mirror) -> perbaiki gambar gelap ->
    deteksi tangan (MediaPipe Tasks) -> tulis hasilnya ke `state`.
    Thread ini TIDAK PERNAH menyentuh Movement secara langsung; main
    thread yang membaca `state` dan memanggil motion.look() dst.
    """

    # Indeks landmark MediaPipe (21 titik):
    #   0 pergelangan, 4 ujung jempol, 8 ujung telunjuk,
    #   9 pangkal jari tengah (= tengah telapak, paling stabil),
    #   12/16/20 ujung jari tengah/manis/kelingking.
    FINGERTIPS = (8, 12, 16, 20)

    def __init__(self, state, lock, camera_index=0):
        super().__init__(daemon=True)
        self.state = state
        self.lock = lock
        self.camera_index = camera_index
        self.stop_event = threading.Event()
        self.night = False
        self.enabled = True
        self._sx = self._sy = None  # posisi tangan yang sudah dihaluskan
        self._prox = 0.0
        self._last_pinch = 0.0
        self._last_fist = 0.0
        self._last_ts = 0

    @staticmethod
    def _dist(a, b):
        return math.hypot(a.x - b.x, a.y - b.y)

    @staticmethod
    def _remap(v, lo=0.15, hi=0.85):
        # Tangan jarang sampai ke tepi frame; petakan area tengah 15%-85%
        # ke seluruh rentang tatapan [-1, 1] supaya gerakan kecil cukup.
        return max(-1.0, min(1.0, 2.0 * (v - lo) / (hi - lo) - 1.0))

    def _set_state(self, **kw):
        with self.lock:
            self.state.update(kw)

    def _handle_hand(self, lm, preview, mean):
        palm = self._dist(lm[0], lm[9]) or 0.05
        tx, ty = lm[9].x, lm[9].y
        if self._sx is None:
            self._sx, self._sy = tx, ty
        else:
            self._sx += (tx - self._sx) * 0.35
            self._sy += (ty - self._sy) * 0.35
        gaze = (self._remap(self._sx), self._remap(self._sy))
        # Jarak tangan: telapak terlihat makin besar saat makin dekat.
        prox = max(0.0, min(1.0, (palm - 0.10) / 0.20))
        self._prox += (prox - self._prox) * 0.20
        now = time.monotonic()
        # Cubit: ujung jempol menempel ujung telunjuk (relatif ke ukuran telapak).
        pinch = self._dist(lm[4], lm[8]) < 0.45 * palm
        # Kepalan: semua ujung jari menekuk dekat ke pergelangan.
        fist = all(self._dist(lm[t], lm[0]) < 1.30 * palm for t in self.FINGERTIPS)
        do_blink = pinch and now - self._last_pinch > 0.7
        do_glitch = fist and now - self._last_fist > 1.5
        if do_blink:
            self._last_pinch = now
        if do_glitch:
            self._last_fist = now
        pts = [(round(p.x * 220), round(p.y * 165)) for p in lm]
        self._set_state(present=True, gaze=gaze, proximity=self._prox,
                        blink=do_blink, glitch=do_glitch,
                        preview=preview, brightness=mean, landmarks=pts,
                        last_seen=now)

    def run(self):
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import vision as mp_vision
        except Exception as exc:  # noqa: BLE001 - mediapipe belum terinstall
            self._set_state(error=f"mediapipe tidak bisa diimpor ({exc}). Jalankan: pip install mediapipe")
            return
        model = ensure_model()
        if model is None:
            self._set_state(error="Model hand_landmarker.task tidak ada dan gagal diunduh.")
            return
        cap = cv2.VideoCapture(self.camera_index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # jangan antre frame lama
        # TIP: kalau kameramu tetap gelap, buka blok di bawah ini (hapus #)
        # dan sesuaikan angkanya — tapi banyak webcam mengabaikan setelan ini,
        # jadi perbaikan software di enhance_for_dark() adalah andalan utama.
        # cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)  # 0.25 = exposure manual
        # cap.set(cv2.CAP_PROP_EXPOSURE, -4)
        # cap.set(cv2.CAP_PROP_BRIGHTNESS, 0.65)
        # cap.set(cv2.CAP_PROP_GAIN, 0.7)
        if not cap.isOpened():
            self._set_state(error=f"Tidak bisa membuka kamera (index {self.camera_index}). "
                                  "Tutup aplikasi lain yang memakai kamera.")
            return
        options = mp_vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5)
        try:
            landmarker = mp_vision.HandLandmarker.create_from_options(options)
        except Exception as exc:  # noqa: BLE001 - model rusak / lib hilang
            cap.release()
            self._set_state(error=f"Gagal membuat HandLandmarker: {exc}")
            return
        try:
            while not self.stop_event.is_set():
                ok, frame = cap.read()
                if not ok:
                    time.sleep(0.05)
                    continue
                frame = cv2.flip(frame, 1)  # mirror: tangan kanan di layar = kanan
                enhanced, mean = enhance_for_dark(frame, night=self.night)
                preview = cv2.resize(enhanced, (220, 165))
                if not self.enabled:
                    self._set_state(present=False, preview=preview,
                                    brightness=mean, landmarks=None)
                    time.sleep(0.05)
                    continue
                rgb = cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                 data=np.ascontiguousarray(rgb))
                ts = int(time.monotonic() * 1000)
                if ts <= self._last_ts:
                    ts = self._last_ts + 1
                self._last_ts = ts
                try:
                    result = landmarker.detect_for_video(image, ts)
                except Exception:  # noqa: BLE001 - frame rusak, lewati saja
                    continue
                if result.hand_landmarks:
                    self._handle_hand(result.hand_landmarks[0], preview, mean)
                else:
                    self._set_state(present=False, preview=preview,
                                    brightness=mean, landmarks=None)
        finally:
            cap.release()
            try:
                landmarker.close()
            except Exception:  # noqa: BLE001 - sudah ditutup / tidak ada
                pass


# ---------------------------------------------------------------------------
# HUD + loop utama (berbasis play() asli, ditambah konsumsi hand tracking)
# ---------------------------------------------------------------------------

def _hud(frame, state, fps, hand_on, night):
    """Status pelacakan + preview kamera di atas frame mata."""
    present = state["present"]
    mean = state["brightness"]
    if state["error"]:
        status, color = "KAMERA: " + state["error"], (0, 0, 255)
    elif not hand_on:
        status, color = "HAND TRACKING: OFF — mode mouse", (0, 255, 255)
    elif present:
        status, color = "TANGAN: TERDETEKSI", (0, 200, 0)
    else:
        status, color = "TANGAN: TIDAK ADA — gerakkan tangan / pakai mouse", (0, 165, 255)
    dark = "GELAP — enhancement AKTIF" if mean < 80 else ("redup" if mean < 120 else "terang")
    info = f"cahaya: {mean:.0f} ({dark})   FPS: {fps:.0f}   H: hand  N: night"
    for text, y, scale, col in ((status, 28, 0.55, color), (info, 52, 0.45, (200, 200, 200))):
        cv2.putText(frame, text, (16, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (10, 10, 10), 3, cv2.LINE_AA)
        cv2.putText(frame, text, (16, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, 1, cv2.LINE_AA)
    preview = state["preview"]
    if preview is not None:
        h, w = frame.shape[:2]
        ph, pw = preview.shape[:2]
        x0, y0 = w - pw - 12, h - ph - 12
        frame[y0:y0 + ph, x0:x0 + pw] = preview
        for (lx, ly) in (state["landmarks"] or []):
            cv2.circle(frame, (x0 + lx, y0 + ly), 3, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.rectangle(frame, (x0, y0), (x0 + pw, y0 + ph), (0, 0, 255), 2)
        cv2.putText(frame, "KAMERA", (x0 + 6, y0 + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)


def play(wait):
    motion = Movement()
    globe, scene = Globe(), Scene()
    paused = False

    # --- hand tracking: state dibagi antara thread kamera & thread utama.
    hand_state = {"present": False, "gaze": (0.0, 0.0), "proximity": 0.0,
                  "blink": False, "glitch": False, "preview": None,
                  "brightness": 0.0, "landmarks": None, "last_seen": 0.0,
                  "error": None}
    hand_lock = threading.Lock()
    tracker = HandTracker(hand_state, hand_lock)
    tracker.start()
    hud = {"state": dict(hand_state), "fps": 0.0, "hand_on": True, "night": False}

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
        _hud(frame, hud["state"], hud["fps"], hud["hand_on"], hud["night"])
        cv2.imshow(TITLE, frame)

    cv2.namedWindow(TITLE, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    try:
        cv2.resizeWindow(TITLE, WIDTH, HEIGHT)
        motion.update(0)
        draw()
        cv2.setMouseCallback(TITLE, on_mouse)
        print("Crimson Eye (hand tracker)   H: hand on/off   N: night mode   R: reference/live   G: glitch   Space: pause   Esc: close", flush=True)
        print("Gerakkan tangan di depan kamera — mata mengikuti telapak tangan. Cubit = kedip, kepalan = glitch.", flush=True)
        previous = time.perf_counter()
        deadline = previous
        seen_visible = False
        while True:
            key = cv2.pollKey() & 0xFF
            visible = cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE)
            if visible >= 1:
                seen_visible = True
            # Hanya anggap jendela ditutup kalau sebelumnya sempat terlihat:
            # di sebagian setup Windows, properti ini sempat 0/-1 tepat
            # setelah jendela dibuat, dan loop langsung berhenti padahal
            # program baru saja jalan.
            if key in (27, ord("q"), ord("Q")) or (seen_visible and visible < 1):
                break
            if key == 32:
                paused = not paused
            elif not paused and key in (ord("r"), ord("R")):
                motion.toggle_replay()
            elif not paused and key in (ord("g"), ord("G")):
                motion.burst()
            elif not paused and key in (ord("h"), ord("H")):
                hud["hand_on"] = not hud["hand_on"]
                tracker.enabled = hud["hand_on"]
                print("Hand tracking:", "ON" if hud["hand_on"] else "OFF (mode mouse)", flush=True)
            elif not paused and key in (ord("n"), ord("N")):
                hud["night"] = not hud["night"]
                tracker.night = hud["night"]
                print("Night mode:", "ON — enhancement gelap maksimal" if hud["night"] else "OFF", flush=True)
            now = time.perf_counter()
            dt = min(now - previous, 0.075)
            if not paused:
                # Konsumsi hasil thread kamera (sekali per frame, lalu bersihkan flag).
                with hand_lock:
                    hs = dict(hand_state)
                    hand_state["blink"] = False
                    hand_state["glitch"] = False
                hud["state"] = hs
                hud["fps"] += (1.0 / max(dt, 1e-3) - hud["fps"]) * 0.05
                if hs["present"] and not motion.replay:
                    motion.look(*hs["gaze"])
                    motion.proximity = hs["proximity"]
                    if hs["blink"]:
                        motion.blink(manual=True)
                    if hs["glitch"]:
                        motion.burst()
                else:
                    # Tangan hilang: pupil kembali normal secara halus.
                    motion.proximity += (0.0 - motion.proximity) * min(1.0, dt * 2)
                motion.update(dt)
                draw()
            previous = now
            # Pace presentation against one monotonic clock. Variations in rendering
            # time do not accumulate as drift over the course of a motion sequence.
            deadline = max(deadline + FRAME_INTERVAL, time.perf_counter())
            remaining = deadline - time.perf_counter()
            if remaining > 0:
                wait(remaining)
    finally:
        tracker.stop_event.set()
        tracker.join(timeout=2)
        cv2.destroyAllWindows()


def run():
    with frame_waiter() as wait:
        play(wait)


if __name__ == "__main__":
    run()
