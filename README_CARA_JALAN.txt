# Panduan Menjalankan RawTheFinest di Antigravity (Lokal)

1. Ekstrak file `RawTheFinest_SiapJalan_Lokal.zip` ke satu folder di laptop kamu.
2. Pastikan file `dataset_activity.zip` yang sudah kamu punya ikut diekstrak ke folder yang SAMA, sehingga strukturnya menjadi:
   - `RawTheFinest_Lokal_Antigravity.ipynb`
   - `dataset_activity/`
     - `distracted_riding/`
     - `normal/`
     - `overtaking/`
     - `smoking/`
     - `weaving/`
3. Buka Terminal di Antigravity, jalankan perintah ini sekali saja:
   ```bash
   pip install --default-timeout=100 pandas matplotlib opencv-python-headless scikit-learn tensorflow
   ```
4. Buka `RawTheFinest_Lokal_Antigravity.ipynb`, lalu klik **Run All**.
