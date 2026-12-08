# Crimson Eye — Hand Tracker (Python)

Mata ASCII 3D crimson dari repo [liamk900/crimson-eye](https://github.com/liamk900/crimson-eye),
tapi tatapannya mengikuti **tangan dari kamera**, bukan kursor.
Kode render (Globe, Scene, Movement) adalah karya asli liamk900 / noah.tech —
file ini hanya menambah pelacakan tangan di atasnya.

## Yang berubah dari versi asli

- **Hand tracking**: webcam + MediaPipe HandLandmarker. Mata mengikuti
  tengah telapak tangan. Gerakin tangan, matanya ngikutin.
- **Tahan gelap**: tiap frame kamera diperbaiki dulu (koreksi gamma + CLAHE)
  sebelum dideteksi, jadi tangan tetap ketemu di ruangan redup/gelap.
  Tekan `N` untuk night mode (enhancement maksimal).
- **Gestur**: cubit (ujung jempol + telunjuk nempel) = kedip,
  kepalan tangan = glitch.
- **Pupil membesar** saat tangan mendekat ke kamera.
- **Mouse tetap jalan** sebagai fallback kalau tangan tidak terdeteksi.
- **HUD**: status pelacakan + preview kecil kamera di pojok kanan bawah,
  jadi langsung kelihatan apakah tanganmu terdeteksi atau tidak.

## Tanpa terminal (Windows, paling gampang)

1. Buka https://github.com/YatzzCompunity/crimson-eye-hand-tracker
   → tombol hijau **Code** → **Download ZIP**.
2. Extract ZIP-nya (klik kanan → Extract All), buka folder hasilnya.
3. **Double-click `run.bat`** — pertama kali dia install dependency
   otomatis (agak lama, tunggu), terus jendela matanya langsung kebuka.
   Kedua kali dan seterusnya tinggal double-click lagi, langsung jalan.

Syarat cuma satu: **Python 3.10–3.12 sudah terinstall** (pas install
centang "Add Python to PATH"). Kalau belum ada, `run.bat` bakal bukain
halaman download-nya otomatis.

## Cara jalanin di VS Code

1. **Buka folder ini di VS Code** (File → Open Folder).
2. **Python 3.10 – 3.12** (cek dengan `python --version` di terminal VS Code).
3. Buat virtual environment di terminal VS Code:

   Windows (PowerShell):
   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   macOS / Linux:
   ```sh
   python3 -m venv .venv
   source .venv/bin/activate
   ```

   Kalau PowerShell menolak aktivasi, jalankan sekali saja:
   `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`
4. Install dependensi:
   ```sh
   pip install -r requirements.txt
   ```
5. Jalankan:
   ```sh
   python crimson_eye_hand.py
   ```
   atau tekan `F5` di VS Code (pilih file `crimson_eye_hand.py` dulu).
6. Kalau Windows menanyakan izin kamera, klik **Allow / Izinkan**.

Model tangan (`hand_landmarker.task`, ~7,8 MB) sudah disertakan di folder
ini, jadi tidak perlu unduh apa-apa lagi. Kalau file itu terhapus, script
akan mengunduhnya otomatis sekali saat pertama jalan.

> Mau versi kursor biasa (tanpa kamera)? Jalankan `python crimson_eye.py`
> — file asli repo, tidak diubah.

## Kontrol

| Input | Aksi |
| --- | --- |
| Gerakkan tangan di depan kamera | Mata mengikuti telapak tangan |
| Cubit (jempol + telunjuk nempel) | Kedip |
| Kepalan tangan | Glitch |
| Dekatkan tangan ke kamera | Pupil membesar |
| Gerakkan mouse / klik | Tetap jalan (fallback kalau tangan tidak terdeteksi) |
| H | Hand tracking on/off |
| N | Night mode on/off (enhancement gelap maksimal) |
| G | Glitch |
| R | Ganti mode live / rekaman gerakan 15,2 detik |
| Space | Pause / lanjut |
| Esc atau Q | Tutup |

## Tips ruangan gelap

- **Tetap butuh sedikit cahaya** — kamera tidak bisa melihat dalam gelap
  total. Yang penting ada cahaya kecil saja: layar laptop, lampu meja,
  atau senter HP.
- **Layar jendela mata ini sendiri cukup terang**: taruh tangan di antara
  kamera dan layar, cahayanya menerangi telapak tanganmu.
- **Tekan `N`** untuk night mode kalau HUD menulis `cahaya: ... (GELAP)`.
- Tangan **30–70 cm dari kamera**, telapak menghadap kamera, jari terbuka.
- Hindari cahaya kuat tepat di belakang tangan (backlight bikin tangan
  jadi siluet hitam — deteksi tetap jalan, tapi lebih sulit).

## Troubleshooting

- **"TANGAN: TIDAK ADA" terus** — cek preview pojok kanan bawah: kalau
  gambarnya gelap gulita, tambah cahaya atau tekan `N`. Kalau gambarnya
  terang tapi tangan tidak terdeteksi, majukan tangan ke tengah frame dan
  buka telapak menghadap kamera.
- **"Tidak bisa membuka kamera"** — tutup aplikasi lain yang memakai kamera
  (Zoom, Discord, browser). Di Windows, cek Settings → Privacy → Camera.
- **`pip install mediapipe` gagal** — pastikan Python 3.10–3.12 (bukan 3.13
  ke atas untuk mediapipe lama). Coba `pip install --upgrade pip` dulu.
- **Model gagal diunduh** — unduh manual dari
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
  lalu letakkan file `hand_landmarker.task` di folder ini.
- **Mata patah-patah / lambat** — turunkan resolusi kamera di
  `crimson_eye_hand.py` (cari `CAP_PROP_FRAME_WIDTH`, ubah 640 → 320).
  Hand tracking jalan di thread terpisah, jadi render mata tidak ikut berat.
- **Mata tidak mengikuti tangan tapi mengikuti mouse** — itu artinya tangan
  sedang tidak terdeteksi (fallback). Lihat HUD: kalau tertulis
  `TANGAN: TIDAK ADA`, ikuti tips gelap di atas.

## File-file

| File | Isi |
| --- | --- |
| `crimson_eye_hand.py` | **File utama (yang diubah)** — jalankan ini |
| `crimson_eye.py` | Versi asli repo (kursor) — tidak diubah |
| `python_globe.py` | Render bola mata ASCII (asli) |
| `python_scene.py` | Kelopak mata + efek CRT (asli) |
| `assets/` | Tekstur mata + rekaman gerakan referensi (asli) |
| `hand_landmarker.task` | Model deteksi tangan MediaPipe |
| `requirements.txt` | Dependensi Python |
