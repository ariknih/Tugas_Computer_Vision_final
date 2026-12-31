Dataset terisi untuk notebook RawTheFinest_UploadManual_Colab.ipynb
Total 110 klip video asli, dikompres 320p/15fps/maks 10 detik.

- normal/            20 klip MOTOR (going straight, ego-view motor)
- weaving/           20 klip MOTOR (weaving through traffic)
- overtaking/        20 klip MOTOR (overtake; belum tentu berbahaya)
- distracted_riding/ 20 klip MOTOR (distracted driving; bukan spesifik HP)
- smoking/           30 klip HMDB51 (kelas smoke, orang umum bukan pemotor)
- phone_use/         kosong: unduhan Kinetics dari YouTube terblokir di
                     mesin ini (0 dari 140 percobaan). Isi manual atau
                     pakai notebook versi semua-dataset di Colab.
- no_helmet/, triple_riding/, dangerous_overtaking/ kosong: sumbernya
  AI City/RideSafe (butuh formulir lisensi) atau rekaman primer.

Sumber & lisensi: MOTOR CC BY-NC 4.0 (riset non-komersial),
HMDB51 CC BY 4.0. Cantumkan di paper. Daftar file: MANIFEST.csv.
Campuran sudut kamera ini untuk demo/pretraining, bukan klaim final paper.
