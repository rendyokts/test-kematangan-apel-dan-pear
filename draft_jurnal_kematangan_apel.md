# Deteksi Kematangan Apel Menggunakan YOLOv8 dan Analisis Dominasi Warna Merah

## Abstrak

Penelitian ini bertujuan untuk membangun sistem deteksi kematangan apel menggunakan model YOLOv8 yang dikombinasikan dengan analisis dominasi warna merah pada permukaan buah. YOLOv8 digunakan untuk mendeteksi objek buah pada citra, sedangkan tingkat kematangan apel diperkirakan berdasarkan rasio piksel merah pada area hasil deteksi. Dataset yang digunakan berasal dari Roboflow dengan total 1200 citra dan empat kelas, yaitu `overripe_apple`, `overripe_pear`, `ripe_apple`, dan `ripe_pear`. Pada eksperimen utama, data dipisahkan menjadi 960 citra training dan 240 citra validasi. Proses pelatihan dilakukan menggunakan model `yolov8n.pt` selama 10 epoch pada ukuran citra 640x640. Hasil evaluasi menunjukkan nilai precision sebesar 0,9951, recall sebesar 0,9961, mAP50 sebesar 0,9922, dan mAP50-95 sebesar 0,8769. Hasil tersebut menunjukkan bahwa YOLOv8 memiliki kemampuan yang sangat baik dalam mendeteksi objek pada dataset yang digunakan. Meskipun demikian, penelitian ini masih memiliki keterbatasan karena dataset tidak hanya berisi apel, tetapi juga pear, sehingga diperlukan penyaringan kelas lebih lanjut apabila penelitian difokuskan khusus pada apel.

**Kata kunci:** YOLOv8, kematangan apel, computer vision, deteksi objek, warna merah

## 1. Pendahuluan

Penentuan tingkat kematangan buah merupakan salah satu aspek penting dalam proses sortasi dan distribusi hasil pertanian. Pada praktik konvensional, penilaian kematangan apel umumnya masih dilakukan secara visual oleh manusia, sehingga hasilnya sangat bergantung pada pengalaman operator dan rentan terhadap inkonsistensi.

Perkembangan computer vision dan deep learning memungkinkan otomatisasi proses identifikasi buah dan klasifikasi tingkat kematangannya. Salah satu model yang banyak digunakan untuk deteksi objek secara real-time adalah YOLO. Versi terbaru, yaitu YOLOv8, menawarkan performa yang baik dengan arsitektur yang ringan dan efisien.

Dalam penelitian ini, YOLOv8 dimanfaatkan untuk mendeteksi posisi buah apel pada citra, kemudian tingkat kematangan ditentukan dengan pendekatan tambahan berupa analisis dominasi warna merah. Pendekatan ini dipilih karena apel matang umumnya menunjukkan warna merah yang lebih dominan pada permukaan buah dibandingkan apel yang belum matang.

## 2. Rumusan Masalah

Rumusan masalah pada penelitian ini adalah sebagai berikut:

1. Bagaimana menerapkan YOLOv8 untuk mendeteksi buah apel pada citra digital?
2. Bagaimana memanfaatkan dominasi warna merah untuk mengidentifikasi tingkat kematangan apel?
3. Seberapa baik performa awal model yang dilatih pada dataset yang tersedia?

## 3. Tujuan Penelitian

Tujuan dari penelitian ini adalah:

1. Membangun sistem deteksi apel berbasis YOLOv8.
2. Menentukan tingkat kematangan apel berdasarkan dominasi warna merah pada area deteksi.
3. Mengevaluasi performa awal model menggunakan metrik precision, recall, dan mAP.

## 4. Metodologi

## 4.1 Dataset

Dataset diperoleh dari Roboflow Universe dengan nama proyek `Apple Ripeness Detection`. Dataset memiliki total 1200 citra. Kelas yang terdapat pada dataset adalah:

- `overripe_apple`
- `overripe_pear`
- `ripe_apple`
- `ripe_pear`

Pada eksperimen utama, dataset dibagi menjadi:

- training: 960 citra
- validasi: 240 citra

Pemisahan ini dilakukan agar evaluasi model lebih objektif dibanding eksperimen awal yang masih menggunakan data training sebagai data validasi.

## 4.2 Tools dan lingkungan

Lingkungan eksperimen yang digunakan:

- Python 3.12.13
- Ultralytics YOLOv8 versi 8.4.41
- PyTorch 2.10.0+cu128
- Perangkat komputasi: Google Colab GPU Tesla T4

## 4.3 Arsitektur sistem

Sistem dibangun dalam dua tahap:

1. YOLOv8 digunakan untuk mendeteksi objek buah pada citra.
2. Area bounding box hasil deteksi dianalisis pada ruang warna HSV untuk menghitung rasio warna merah.

Rasio warna merah kemudian digunakan untuk mengelompokkan buah ke dalam kategori:

- `belum_matang`
- `setengah_matang`
- `matang`

Pada implementasi awal, model deteksi dilatih menggunakan kelas bawaan dataset, sedangkan analisis warna merah digunakan pada tahap inferensi untuk memperkirakan kematangan apel.

## 4.4 Proses pelatihan

Pelatihan dilakukan menggunakan model awal `yolov8n.pt` dengan konfigurasi:

- Epoch: 10
- Batch size: 16
- Ukuran citra: 640x640
- Optimizer: AdamW otomatis dari Ultralytics
- Perangkat komputasi: Google Colab GPU Tesla T4

Perintah training yang digunakan:

```bash
python3 test_kematangan.py train \
  --data data_apple_example.yaml \
  --model yolov8n.pt \
  --epochs 10
```

## 4.5 Metrik evaluasi

Evaluasi model dilakukan menggunakan metrik:

- Precision
- Recall
- mAP50
- mAP50-95

Selain itu, selama training juga diamati nilai:

- box loss
- classification loss
- distribution focal loss

## 5. Hasil dan Pembahasan

## 5.1 Hasil training

Pelatihan selama 10 epoch menghasilkan ringkasan evaluasi sebagai berikut:

| Metrik | Nilai |
|---|---:|
| Precision | 0.9951 |
| Recall | 0.9961 |
| mAP50 | 0.9922 |
| mAP50-95 | 0.8769 |

Hasil per kelas adalah:

| Kelas | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| overripe_apple | 0.999 | 1.000 | 0.995 | 0.8847 |
| overripe_pear | 0.983 | 0.984 | 0.984 | 0.8170 |
| ripe_apple | 1.000 | 1.000 | 0.995 | 0.8719 |
| ripe_pear | 0.998 | 1.000 | 0.995 | 0.9341 |

Nilai loss pada epoch terakhir:

- box loss: 0.5150
- cls loss: 0.4002
- dfl loss: 0.8884

## 5.2 Analisis hasil

Secara umum, nilai precision, recall, dan mAP menunjukkan performa yang sangat tinggi. Hal ini mengindikasikan bahwa model mampu mempelajari pola pada dataset dengan baik. Nilai mAP50-95 sebesar 0,8769 menunjukkan kualitas deteksi yang baik pada berbagai tingkat IoU yang lebih ketat.

Berbeda dengan eksperimen awal, evaluasi pada tahap ini dilakukan menggunakan data validasi yang terpisah dari data training. Dengan demikian, hasil yang diperoleh lebih layak digunakan sebagai dasar analisis performa model.

Meski demikian, hasil ini tetap perlu dibaca secara hati-hati karena komposisi dataset masih mencampurkan apel dan pear. Oleh sebab itu, performa model pada penelitian ini lebih tepat disebut sebagai performa deteksi kematangan buah pada dataset tertentu, belum sepenuhnya representatif untuk kematangan apel saja.

## 5.3 Relevansi analisis warna merah

Pendekatan analisis dominasi warna merah digunakan karena tingkat kematangan apel umumnya berkorelasi dengan perubahan warna kulit buah. Setelah YOLOv8 mendeteksi lokasi apel, area tersebut diproses pada ruang warna HSV untuk menghitung rasio piksel merah.

Pendekatan ini memiliki beberapa kelebihan:

- sederhana untuk diimplementasikan
- mudah dipahami secara visual
- cocok untuk kasus apel merah

Namun, ada juga beberapa keterbatasan:

- sensitif terhadap pencahayaan
- sensitif terhadap bayangan dan background
- kurang cocok untuk varietas apel dengan warna dasar non-merah

## 6. Kesimpulan

Berdasarkan eksperimen yang dilakukan, YOLOv8 dapat digunakan untuk mendeteksi buah pada dataset kematangan buah dengan performa yang sangat baik. Model `yolov8n` yang dilatih selama 10 epoch menghasilkan precision 0,9951, recall 0,9961, mAP50 0,9922, dan mAP50-95 0,8769.

Hasil tersebut lebih kuat dibanding eksperimen awal karena evaluasi dilakukan pada data validasi yang telah dipisahkan dari data training. Dengan demikian, performa model dapat dianggap lebih representatif terhadap data yang tidak digunakan selama pelatihan.

Pendekatan kombinasi YOLOv8 dan analisis warna merah menunjukkan potensi yang baik untuk sistem deteksi kematangan apel secara otomatis, meskipun penelitian lanjutan tetap diperlukan untuk memfokuskan dataset hanya pada kelas apel.

## 7. Saran

Beberapa saran untuk pengembangan penelitian selanjutnya:

1. Menyaring dataset agar hanya berisi kelas apel jika fokus penelitian memang hanya pada apel.
2. Menambahkan data uji terpisah selain data validasi.
3. Meningkatkan jumlah epoch dan membandingkan hasilnya dengan model YOLOv8 lain seperti `yolov8s` atau `yolov8m`.
4. Menguji model pada citra baru di luar dataset Roboflow.
5. Membandingkan YOLOv8 dengan metode klasifikasi lain untuk analisis kematangan buah.

## 8. Kontribusi Implementasi

Implementasi pada penelitian ini menggunakan script Python yang:

- melatih model YOLOv8
- melakukan deteksi objek apel
- menghitung rasio warna merah pada area apel
- memberikan label kematangan berdasarkan dominasi warna merah

## 9. Keterbatasan Penelitian

Keterbatasan pada tahap saat ini:

- dataset masih mengandung pear, bukan hanya apel
- pengukuran kematangan berbasis warna belum mempertimbangkan tekstur atau pencahayaan secara mendalam
- penelitian masih bergantung pada karakteristik dataset tertentu

## 10. Referensi Awal

Berikut referensi awal yang dapat digunakan untuk melengkapi jurnal:

1. Jocher, G., et al. Ultralytics YOLO Documentation. https://docs.ultralytics.com/
2. Roboflow Universe. Apple Ripeness Detection Dataset. https://universe.roboflow.com/test1fruitrec/apple-ripeness-detection/dataset/1
3. Redmon, J., et al. YOLO: You Only Look Once. arXiv.
4. Ultralytics YOLOv8 GitHub Repository. https://github.com/ultralytics/ultralytics
