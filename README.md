# RawTheFinest × ATCS Dishub Bandung — Deteksi Aktivitas & Pelanggaran Pengendara Motor

Prototipe sistem pemantauan lalu lintas bergaya **Area Traffic Control System (ATCS)** untuk deteksi aktivitas dan pelanggaran pengendara sepeda motor berbasis Computer Vision, dilengkapi antarmuka web lokal dan modul pembelajaran interaktif Convolutional Neural Network (CNN).

---

## Arsitektur Sistem & Alur Deteksi

Sistem memadukan tiga komponen model utama pada [activity_inference.py](activity_inference.py) dan [rider_detector.py](rider_detector.py):

1. **Deteksi & Pelacakan Unit Pengendara (`YoloOnnxDetector` + `RiderTracker`)**
   - Menggunakan model `models/yolov8n.onnx` melalui **OpenCV DNN** (tanpa ketergantungan runtime PyTorch).
   - Mendeteksi kelas COCO `person`, `motorcycle`, `bicycle`, dan `cell phone`, mengelompokkan pengendara/penumpang ke tiap unit sepeda motor (`RiderUnit`), mengestimasi kotak kepala, serta melacak unit pengendara antar frame.
2. **Klasifikasi Helm (`outputs_activity/helmet_head_classifier.keras`)**
   - Backbone **MobileNetV2** (ImageNet, input `96×96` RGB) dengan klasifikasi biner `helmet` vs `no_helmet` pada setiap *crop* kepala pengendara.
3. **Klasifikasi Aktivitas Berbasis Sekuens (`outputs_activity/best_cnn_bilstm_activity.keras`)**
   - Arsitektur **CNN-BiLSTM**: `TimeDistributed(MobileNetV2)` (input `16 × 112 × 112 × 3` RGB) → `GlobalAveragePooling2D` (`1280` fitur per frame) → `Bidirectional(LSTM(128))` → `Dense(128, relu)` → `Dense(8, softmax)`.
   - Inferensi dijalankan dalam mode *split-stage* (`encode_frames` + `classify_seq`) agar responsif di CPU.

---

## Kelas Aktivitas & Komposisi Dataset

Model mendukung **8 kelas aktif** dari gabungan `dataset_activity/` dan `dataset_cctv_riders/` (total **157 klip video**), serta **1 kelas cadangan** (`dangerous_overtaking`) yang belum memiliki data latih:

| Kelas | Label Tampilan | `dataset_activity/` | `dataset_cctv_riders/` | Status Latih |
| :--- | :--- | :---: | :---: | :---: |
| `normal` | Normal (Aman) | 20 | 6 | Aktif |
| `no_helmet` | Tidak Pakai Helm | 0 | 9 | Aktif |
| `phone_use` | Main HP | 0 | 7 | Aktif |
| `triple_riding` | Dempet Tiga (Bonceng 3) | 0 | 10 | Aktif |
| `weaving` | Weaving (Zig-Zag) | 20 | 0 | Aktif |
| `smoking` | Sedang Merokok | 30 | 15 | Aktif |
| `overtaking` | Menyalip (Overtaking) | 20 | 0 | Aktif |
| `distracted_riding` | Berkendara Terdistraksi | 20 | 0 | Aktif |
| `dangerous_overtaking` | Menyalip Berbahaya | 0 | 0 | Cadangan |

Selain klip video di atas:
- **`dataset_cctv_heads/`** berisi **679 gambar** kepala (`96×96` px): `163` gambar `helmet` dan `516` gambar `no_helmet`.
- **5 video CCTV uji di root** (`gemini_generated_video_*.mp4`) digunakan sebagai sumber ekstraksi `dataset_cctv_riders/` dan `dataset_cctv_heads/` melalui [prepare_cctv_training_data.py](prepare_cctv_training_data.py), sekaligus diputar pada simulasi kamera dashboard.
- Sumber dataset dasar di `dataset_activity/` (lihat [dataset_activity/README_DATASET.txt](dataset_activity/README_DATASET.txt) dan [dataset_activity/MANIFEST.csv](dataset_activity/MANIFEST.csv)) berasal dari **MOTOR** (`CC BY-NC 4.0`) dan **HMDB51** (`CC BY 4.0`).

---

## Hasil Evaluasi Model (`outputs_activity/`)

### 1. CNN-BiLSTM (8 Kelas Aktivitas)
Dilatih pada 157 klip dengan pembagian **109 train** (diaugmentasi 3× menjadi 327 sampel: asli, flip horizontal, brightness `1.10×`), **24 validation**, dan **24 test** (lihat [outputs_activity/labels.json](outputs_activity/labels.json), [outputs_activity/evaluation_metrics.csv](outputs_activity/evaluation_metrics.csv), dan [outputs_activity/classification_report.csv](outputs_activity/classification_report.csv)):

| Metrik (Data Uji, `n = 24`) | Skor |
| :--- | :---: |
| **Accuracy** | **62.50%** |
| **Precision Macro** | **63.54%** |
| **Recall Macro** | **55.51%** |
| **F1-Score Macro** | **57.10%** |

### 2. Helmet Head Classifier (2 Kelas: `helmet` vs `no_helmet`)
Dilatih pada 679 gambar kepala dengan split 80/20 (lihat [outputs_activity/helmet_metrics.json](outputs_activity/helmet_metrics.json)):

| Metrik (Data Validasi) | Skor |
| :--- | :---: |
| **Validation Accuracy** | **96.32%** |
| **Validation F1 Macro** | **94.95%** |

<p align="center">
  <img src="outputs_activity/training_history.png" alt="Training History CNN-BiLSTM" width="48%" />
  <img src="outputs_activity/confusion_matrix.png" alt="Confusion Matrix CNN-BiLSTM" width="48%" />
</p>

---

## Fitur Aplikasi Web (`web_app.py`)

Server Flask lokal ([web_app.py](web_app.py)) menyajikan antarmuka di `web/` ([index.html](web/index.html), [app.js](web/app.js), [styles.css](web/styles.css)) dengan 5 halaman utama:

1. **Beranda**: Ringkasan KPI (jumlah kamera, akurasi model, total klip, pelanggaran live), katalog kelas aktivitas, pratinjau kamera, dan log deteksi terbaru.
2. **Peta Kamera**: Visualisasi 6 titik pantau persimpangan Bandung (`CAM-01` s.d. `CAM-06`) menggunakan **Leaflet.js** serta mode **Wall Map Offline (SVG)**.
3. **Live CCTV**: Stream MJPEG real-time dengan overlay bounding box per unit pengendara, telemetri AI (kelas, confidence, latency, FPS), simulasi imbauan suara ATCS, serta form unggah/uji video mandiri (`.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`, maks. 120 MB) beserta unduhan video hasil anotasi.
4. **Grafik Pelanggaran**: Metrik evaluasi uji per kelas, distribusi deteksi live, kurva training/validasi, confusion matrix, dan ekspor log ke CSV.
5. **Belajar CNN**: Eksplorasi interaktif arsitektur CNN-BiLSTM, simulator kernel konvolusi 2D `3×3` (Sobel X/Y, Laplacian Edge, Sharpen, Box Blur, Identitas, dan custom), kalkulator piksel patch `7×7`, visualisasi *feature map* nyata dari MobileNetV2 terlatih, serta kuis singkat.

---

## Struktur Direktori

```text
Tugas_Computer_Vision_final/
├── web_app.py                              # Server Flask & API endpoints dashboard + lab CNN
├── activity_inference.py                   # Inferensi split-stage CNN-BiLSTM, Helmet, & overlay video
├── rider_detector.py                       # Detektor YOLOv8n ONNX (OpenCV DNN) & RiderTracker
├── train_models.py                         # Training Helmet Head Classifier & 8-class CNN-BiLSTM
├── prepare_cctv_training_data.py           # Ekstraktor klip rider & crop kepala dari 5 video CCTV
├── RawTheFinest_Lokal_Antigravity.ipynb    # Notebook eksperimen lokal
├── README_CARA_JALAN.txt                   # Catatan singkat menjalankan notebook lokal
├── web/                                    # Frontend dashboard (index.html, app.js, styles.css)
├── models/                                 # Model detektor objek (yolov8n.onnx, yolov8n.pt)
├── outputs_activity/                       # Model .keras terlatih, metrik evaluasi, log, & grafik
├── dataset_activity/                       # 110 klip video referensi (MOTOR & HMDB51) + MANIFEST.csv
├── dataset_cctv_riders/                    # 47 klip track pengendara hasil ekstraksi CCTV
├── dataset_cctv_heads/                     # 679 crop kepala (helmet / no_helmet)
├── gemini_generated_video_*.mp4            # 5 video simulasi CCTV persimpangan
└── Laporan_Conference_ATCS_RawTheFinest*.docx  # Dokumen laporan (ID, EN, dan versi utama)
```

---

## Cara Menjalankan di Lokal

### 1. Prasyarat & Instalasi Dependensi
Disarankan menggunakan Python virtual environment (`.venv`). Proyek ini teruji pada **Python 3.13** dengan paket utama berikut:

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install --default-timeout=100 flask opencv-python-headless tensorflow numpy pandas scikit-learn matplotlib werkzeug
```

### 2. Menjalankan Web Dashboard & Lab CNN
```bash
python web_app.py
```
Secara default server berjalan di `http://127.0.0.1:5000`. Opsi host/port dapat diatur melalui argumen CLI:
```bash
python web_app.py --host 0.0.0.0 --port 8000
```

### 3. Training Ulang Model (Opsional)
Model terlatih sudah tersedia di `outputs_activity/`. Untuk menyiapkan ulang dataset CCTV atau melatih ulang model dari awal:
```bash
# (Opsional) Ekstrak ulang dataset_cctv_riders/ dan dataset_cctv_heads/
python prepare_cctv_training_data.py

# Latih model (hapus outputs_activity/helmet_head_classifier.keras jika ingin melatih ulang helmet classifier)
python train_models.py
```

### 4. Menjalankan Notebook (Opsional)
Buka [RawTheFinest_Lokal_Antigravity.ipynb](RawTheFinest_Lokal_Antigravity.ipynb) di Jupyter/VS Code/Antigravity dengan kernel `.venv` lalu jalankan **Run All** (lihat juga [README_CARA_JALAN.txt](README_CARA_JALAN.txt)).

---

## Ringkasan Endpoint API (`web_app.py`)

| Endpoint | Metode | Deskripsi |
| :--- | :---: | :--- |
| `/` | `GET` | Halaman utama dashboard web |
| `/api/health` | `GET` | Status warmup dan kesiapan model (CNN-BiLSTM, YOLOv8n, Helmet) |
| `/api/overview` | `GET` | KPI ringkas, katalog kelas, daftar kamera, dan log terbaru |
| `/api/analytics` | `GET` | Metrik uji, confusion matrix, kurva training, dan statistik pelanggaran live |
| `/api/cameras/<cam_id>/stream` | `GET` | Live MJPEG stream dengan bounding box & prediksi real-time |
| `/api/cameras/<cam_id>/snapshot` | `GET` | Frame JPEG snapshot terakhir kamera |
| `/api/cameras/<cam_id>/state` | `GET` | Telemetri & log terbaru per kamera |
| `/api/cameras/<cam_id>/speaker` | `POST` | Mencatat simulasi imbauan suara ATCS untuk kamera tertentu |
| `/api/sample-videos` | `GET` | Daftar video uji CCTV dan sampel dataset lokal |
| `/api/predict-video` | `POST` | Analisis video unggahan (`multipart/form-data`) atau sampel (`JSON`) |
| `/api/jobs/<job_id>/stream` | `GET` | MJPEG stream hasil video yang sudah dianotasi |
| `/api/jobs/<job_id>/download` | `GET` | Unduh video `.mp4` hasil anotasi |
| `/api/cnn-learn/convolve` | `POST` | Jalankan konvolusi kernel `3×3` & ekstrak feature map MobileNetV2 |
| `/api/outputs/<filename>` | `GET` | Akses artefak output yang diizinkan di `outputs_activity/` |

---

## Laporan Terkait

Dokumen laporan konferensi tersedia langsung di repositori:
- [Laporan_Conference_ATCS_RawTheFinest.docx](Laporan_Conference_ATCS_RawTheFinest.docx)
- [Laporan_Conference_ATCS_RawTheFinest_ID.docx](Laporan_Conference_ATCS_RawTheFinest_ID.docx)
- [Laporan_Conference_ATCS_RawTheFinest_EN.docx](Laporan_Conference_ATCS_RawTheFinest_EN.docx)
