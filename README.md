# Project Computer Vision — Portal 2D Filter & Antigravity Gesture Launcher

Aplikasi desktop Computer Vision berbasis **Python**, **OpenCV**, dan **MediaPipe Hand Landmarker** dengan deteksi angka tangan (`0–5`), peluncur otomatis aplikasi **Antigravity** saat gestur angka `3`, serta efek **Portal 2D Filter Berlapis (`Portal de Filtros`)** dari pertemuan pasangan jari kedua tangan.

## Fitur Utama

1. **Mode 2 Tangan → Garis Elastis & Portal 2D Filter Berlapis**
   - **Sentuhkan 2 Ibu Jari (`Jempol Kiri ↔ Jempol Kanan`)** → Mengaktifkan **Garis #1**. Saat kedua tangan direnggangkan, garis tetap tersambung **tanpa terputus** hingga 2 ibu jari bertemu lagi.
   - **Sentuhkan 2 Telunjuk (`Telunjuk Kiri ↔ Telunjuk Kanan`)** → Mengaktifkan **Garis #2** dan langsung membentuk **Bentuk 2D Portal #1 (Filter Cyber Violet)** di antara kedua tangan.
   - **Sentuhkan 2 Jari Tengah (`Tengah Kiri ↔ Tengah Kanan`)** → Mengaktifkan **Garis #3** dan menambah **Bentuk 2D Portal #2 (Filter Thermal Rainbow)** tepat di atasnya.
   - **Sentuhkan 2 Jari Manis / 2 Kelingking** → Menambah lapis portal 2D berikutnya (**Neon Edge** & **X-Ray**).
   - **Mematikan**: Sentuhkan kembali pasangan jari yang sama untuk mematikan garis tersebut, atau tekan `C` untuk reset semua.
2. **Mode 1 Tangan → Deteksi Angka (`0–5`) & Trigger Antigravity**
   - Mendeteksi angka `0–5` dari total jari yang terbuka (tangan kanan maupun kiri, kombinasi 3 jari apa pun dikenali sebagai angka `3`).
   - Tahan angka **3** selama **1.5 detik** untuk membuka **Antigravity** (atau otomatis memfokuskan jendelanya jika sudah berjalan) dengan cooldown `6 detik` dan suara chime halus.

## Instalasi & Cara Menjalankan

```powershell
git clone https://github.com/YakkPut18/Webcam-Project-Gabut-.git "Project Computer Vision"
cd "Project Computer Vision"
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

Atau di Windows cukup klik dua kali **`run.bat`** (otomatis membuat `.venv` dan menginstal dependensi jika belum ada).

## Kontrol Keyboard

| Tombol | Fungsi |
| :--- | :--- |
| `F` | Ganti preset **Filter Portal 2D** (Portal Berlapis, Dual Split, Thermal, Violet, Neon Edge, X-Ray, Neon Glass) |
| `Spasi` | Stamp / kunci portal 2D atau garis aktif ke layar |
| `Z` | Undo (hapus stamp terakhir atau matikan garis pasangan teratas) |
| `C` | Reset semua garis, portal 2D, dan stamp |
| `K` | Ganti warna border neon |
| `V` | Ganti kamera secara live |
| `S` | Simpan tangkapan layar ke folder `captures/` (PNG) |
| `D` | Toggle Debug Landmark & rasio jarak pasangan jari |
| `B` | Toggle Kanvas Gelap |
| `M` | Mute / Unmute suara chime |
| `Q` / `Esc` | Keluar |

## Struktur Folder

```text
Project Computer Vision/
├── main.py                  # Entry point aplikasi webcam & HUD
├── config.json              # Konfigurasi kamera, sensitivitas & path Antigravity
├── requirements.txt         # Dependensi Python
├── run.bat                  # Launcher 1-klik Windows
├── models/
│   └── hand_landmarker.task # Model MediaPipe Hand Landmarker
├── src/
│   ├── app_launcher.py      # Launcher & window-focus Antigravity
│   ├── config.py            # Loader konfigurasi
│   ├── hand_tracker.py      # Wrapper MediaPipe HandLandmarker
│   ├── number_detector.py   # Deteksi angka 0-5 & timer angka 3
│   ├── renderer.py          # Renderer Modern AR / Neon HUD & Filter Portal 2D
│   ├── shape_builder.py     # Logika cross-hand toggle garis & portal 2D berlapis
│   └── sound.py             # Umpan balik chime Windows
└── tests/
    └── test_gestures.py     # Unit test otomatis
```
