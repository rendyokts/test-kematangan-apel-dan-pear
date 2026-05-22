# BAB I PENDAHULUAN

## 1.1 Latar Belakang

Penentuan tingkat kematangan buah merupakan tahapan penting dalam proses sortasi, distribusi, dan pemasaran hasil pertanian. Pada praktik konvensional, penilaian kematangan apel umumnya dilakukan secara visual oleh manusia berdasarkan warna kulit, tekstur, dan kondisi permukaan buah. Pendekatan tersebut memiliki keterbatasan karena sangat bergantung pada pengalaman operator, rentan terhadap subjektivitas, dan sulit menjaga konsistensi pada skala besar.

Perkembangan computer vision dan deep learning membuka peluang untuk membangun sistem penilaian kematangan buah yang lebih objektif dan otomatis. Salah satu metode deteksi objek yang banyak digunakan adalah YOLO (You Only Look Once), terutama karena memiliki kecepatan inferensi yang tinggi dan performa yang baik. Pada penelitian ini, YOLOv8 digunakan untuk mendeteksi objek buah, kemudian tingkat kematangan apel diperkirakan menggunakan analisis dominasi warna merah pada area hasil deteksi.

Pendekatan ini dipilih karena apel matang umumnya memiliki dominasi warna merah yang lebih tinggi dibandingkan apel yang belum matang atau terlalu matang. Dengan menggabungkan deteksi objek dan analisis warna, sistem diharapkan dapat membantu proses identifikasi kematangan buah secara otomatis.

## 1.2 Rumusan Masalah

Rumusan masalah dalam penelitian ini adalah sebagai berikut:

1. Bagaimana menerapkan YOLOv8 untuk mendeteksi objek buah pada citra digital?
2. Bagaimana memanfaatkan dominasi warna merah untuk memperkirakan tingkat kematangan apel?
3. Bagaimana performa model YOLOv8 pada dataset kematangan buah yang digunakan?

## 1.3 Batasan Masalah

Batasan masalah pada penelitian ini adalah:

1. Model deteksi menggunakan YOLOv8 dengan bobot awal `yolov8n.pt`.
2. Dataset berasal dari Roboflow Universe dan terdiri atas kelas `overripe_apple`, `overripe_pear`, `ripe_apple`, dan `ripe_pear`.
3. Penentuan kematangan apel pada tahap inferensi dilakukan menggunakan analisis dominasi warna merah pada area bounding box hasil deteksi.
4. Eksperimen utama dilakukan di Google Colab menggunakan GPU Tesla T4.
5. Penelitian ini belum memisahkan dataset khusus apel saja, sehingga hasil deteksi masih mencakup pear.

## 1.4 Tujuan Penelitian

Tujuan penelitian ini adalah:

1. Membangun model deteksi objek buah menggunakan YOLOv8.
2. Mengembangkan mekanisme estimasi kematangan apel berbasis dominasi warna merah.
3. Mengevaluasi performa model menggunakan metrik precision, recall, mAP50, dan mAP50-95.

## 1.5 Manfaat Penelitian

Manfaat dari penelitian ini adalah:

1. Memberikan solusi awal untuk otomatisasi penilaian kematangan buah.
2. Menjadi referensi implementasi YOLOv8 untuk kasus pertanian berbasis citra.
3. Menjadi dasar pengembangan sistem sortasi buah yang lebih efisien dan objektif.

# BAB II TINJAUAN PUSTAKA

## 2.1 Computer Vision untuk Deteksi Buah

Computer vision merupakan bidang yang mempelajari bagaimana komputer dapat mengekstraksi informasi dari citra atau video. Dalam sektor pertanian, computer vision banyak digunakan untuk klasifikasi buah, deteksi penyakit tanaman, identifikasi kualitas panen, dan estimasi kematangan buah.

## 2.2 YOLOv8

YOLOv8 adalah salah satu versi terbaru dari keluarga model YOLO yang dikembangkan untuk deteksi objek secara real-time. Model ini dirancang agar efisien, ringan, dan mampu memberikan performa tinggi. Keunggulan YOLOv8 terletak pada kemampuannya melakukan prediksi lokasi objek dan kelas secara langsung dalam satu tahap.

Pada penelitian ini digunakan `yolov8n.pt`, yaitu varian YOLOv8 nano. Model ini dipilih karena memiliki ukuran relatif kecil, kebutuhan komputasi rendah, dan tetap mampu memberikan hasil deteksi yang baik.

## 2.3 Kematangan Apel Berdasarkan Warna

Warna kulit buah merupakan salah satu indikator visual utama dalam menentukan kematangan apel. Pada banyak varietas apel merah, tingkat kematangan berkorelasi dengan peningkatan dominasi warna merah pada permukaan kulit. Oleh karena itu, analisis warna dapat digunakan sebagai pendekatan sederhana untuk mengestimasi tingkat kematangan.

Pada penelitian ini, ruang warna HSV digunakan untuk mendeteksi piksel merah karena lebih stabil dalam memisahkan informasi hue dibandingkan ruang warna RGB.

## 2.4 Metrik Evaluasi

Beberapa metrik yang digunakan dalam evaluasi model adalah:

1. Precision, yaitu proporsi prediksi positif yang benar.
2. Recall, yaitu proporsi objek aktual yang berhasil dideteksi.
3. mAP50, yaitu rata-rata average precision pada IoU 0,50.
4. mAP50-95, yaitu rata-rata average precision pada rentang IoU 0,50 sampai 0,95.

Metrik tersebut umum digunakan dalam evaluasi model deteksi objek karena dapat menggambarkan ketepatan dan kelengkapan hasil deteksi.

# BAB III METODOLOGI PENELITIAN

## 3.1 Dataset

Dataset diperoleh dari Roboflow Universe dengan nama proyek `Apple Ripeness Detection`. Dataset terdiri atas 1200 citra dengan empat kelas:

1. `overripe_apple`
2. `overripe_pear`
3. `ripe_apple`
4. `ripe_pear`

Pada eksperimen utama, dataset dibagi menjadi:

1. 960 citra untuk training
2. 240 citra untuk validasi

Pembagian ini dilakukan agar evaluasi model lebih objektif.

## 3.2 Lingkungan Eksperimen

Lingkungan eksperimen yang digunakan adalah:

1. Python 3.12.13
2. Ultralytics YOLOv8 versi 8.4.41
3. PyTorch 2.10.0+cu128
4. Google Colab GPU Tesla T4

## 3.3 Tahapan Penelitian

Tahapan penelitian dilakukan sebagai berikut:

1. Menyiapkan dataset format YOLO.
2. Membagi dataset menjadi data training dan validasi.
3. Melatih model YOLOv8 menggunakan bobot awal `yolov8n.pt`.
4. Mengevaluasi model menggunakan metrik deteksi objek.
5. Melakukan inferensi pada gambar uji.
6. Menghitung dominasi warna merah pada area apel hasil deteksi.
7. Menentukan tingkat kematangan apel berdasarkan rasio warna merah.

## 3.4 Proses Training

Konfigurasi training pada eksperimen utama adalah:

1. Model: `yolov8n.pt`
2. Epoch: `10`
3. Batch size: `16`
4. Ukuran citra: `640 x 640`
5. Optimizer: `AdamW` otomatis dari Ultralytics

Perintah training:

```bash
python3 test_kematangan.py train \
  --data data_apple_example.yaml \
  --model yolov8n.pt \
  --epochs 10
```

## 3.5 Analisis Kematangan Berbasis Warna

Setelah objek terdeteksi oleh YOLOv8, area bounding box dipotong dan diproses pada ruang warna HSV. Piksel dengan rentang hue merah dihitung untuk memperoleh rasio warna merah terhadap area buah. Berdasarkan rasio tersebut, sistem memberikan label:

1. `belum_matang`
2. `setengah_matang`
3. `matang`

## 3.6 Metrik Evaluasi

Metrik evaluasi yang digunakan adalah:

1. Precision
2. Recall
3. mAP50
4. mAP50-95

# BAB IV HASIL DAN PEMBAHASAN

## 4.1 Hasil Training

Hasil evaluasi model setelah training selama 10 epoch adalah sebagai berikut:

| Metrik | Nilai |
|---|---:|
| Precision | 0.9951 |
| Recall | 0.9961 |
| mAP50 | 0.9922 |
| mAP50-95 | 0.8769 |

Hasil per kelas:

| Kelas | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| overripe_apple | 0.999 | 1.000 | 0.995 | 0.8847 |
| overripe_pear | 0.983 | 0.984 | 0.984 | 0.8170 |
| ripe_apple | 1.000 | 1.000 | 0.995 | 0.8719 |
| ripe_pear | 0.998 | 1.000 | 0.995 | 0.9341 |

Nilai loss pada epoch terakhir:

1. Box loss: `0.5150`
2. Classification loss: `0.4002`
3. DFL loss: `0.8884`

## 4.2 Pembahasan Hasil

Berdasarkan hasil evaluasi, model menunjukkan performa yang sangat baik pada dataset yang digunakan. Nilai precision sebesar 0.9951 menunjukkan bahwa hampir semua prediksi objek yang dihasilkan model adalah benar. Nilai recall sebesar 0.9961 menunjukkan bahwa hampir seluruh objek pada data validasi berhasil dideteksi.

Nilai mAP50 sebesar 0.9922 menunjukkan akurasi deteksi yang sangat tinggi pada ambang IoU 0,50. Sementara itu, nilai mAP50-95 sebesar 0.8769 menunjukkan bahwa model tetap memiliki kualitas deteksi yang baik pada evaluasi yang lebih ketat.

Hasil tersebut lebih kuat dibanding eksperimen awal karena proses validasi dilakukan pada data yang terpisah dari data training. Dengan demikian, performa model lebih representatif terhadap kemampuan generalisasi pada data yang belum digunakan dalam pelatihan.

## 4.3 Analisis Keterbatasan

Walaupun hasil deteksi sangat baik, terdapat beberapa keterbatasan:

1. Dataset masih mencampurkan apel dan pear.
2. Penelitian belum menggunakan data test terpisah.
3. Estimasi kematangan berbasis warna merah masih sensitif terhadap pencahayaan, bayangan, dan variasi warna buah.
4. Hasil penelitian lebih tepat disebut sebagai deteksi kematangan buah pada dataset tertentu, belum murni deteksi kematangan apel saja.

## 4.4 Implikasi Penelitian

Penelitian ini menunjukkan bahwa kombinasi YOLOv8 dan analisis dominasi warna merah dapat digunakan sebagai pendekatan awal untuk membangun sistem deteksi kematangan buah secara otomatis. Sistem seperti ini berpotensi diterapkan pada proses sortasi hasil panen, inspeksi kualitas, dan otomasi pascapanen.

## 4.5 Matriks Evaluasi Eksperimen Lokal

Sebagai dokumentasi tambahan, penelitian ini juga menyimpan hasil eksperimen lokal awal pada folder `runs/detect/runs/apple_ripeness/train-6`. Eksperimen tersebut dijalankan secara lokal selama 1 epoch dan menghasilkan metrik sebagai berikut:

Tabel 4.1 Matriks evaluasi eksperimen lokal

| Metrik | Nilai |
|---|---:|
| Precision | 0.98855 |
| Recall | 0.99214 |
| mAP50 | 0.99129 |
| mAP50-95 | 0.82776 |
| Train box loss | 0.70853 |
| Train cls loss | 1.59063 |
| Train dfl loss | 1.01296 |
| Val box loss | 0.64034 |
| Val cls loss | 1.44758 |
| Val dfl loss | 0.96398 |

Matriks ini diambil dari file `results.csv` pada eksperimen lokal. Hasil tersebut berguna sebagai pembanding awal, tetapi tidak dijadikan hasil utama penelitian karena eksperimen utama yang lebih representatif dilakukan di Google Colab dengan pemisahan data training dan validasi yang lebih jelas.

Interpretasi dari matriks evaluasi tersebut adalah sebagai berikut:

1. Precision sebesar `0.98855` menunjukkan bahwa hampir seluruh bounding box yang diprediksi model merupakan prediksi yang benar. Dengan kata lain, tingkat false positive pada eksperimen lokal relatif rendah.
2. Recall sebesar `0.99214` menunjukkan bahwa hampir semua objek pada data validasi berhasil ditemukan oleh model. Nilai ini menandakan tingkat false negative juga rendah.
3. Nilai mAP50 sebesar `0.99129` menunjukkan bahwa model memiliki performa deteksi yang sangat tinggi pada ambang Intersection over Union (IoU) 0,50. Pada ambang ini, prediksi bounding box model sangat dekat dengan label ground truth.
4. Nilai mAP50-95 sebesar `0.82776` menunjukkan performa model masih baik pada evaluasi yang lebih ketat, yaitu pada rentang IoU 0,50 sampai 0,95. Penurunan dari mAP50 ke mAP50-95 menunjukkan bahwa walaupun model sangat baik dalam menemukan objek, presisi lokasi bounding box masih dapat ditingkatkan.
5. Train box loss sebesar `0.70853` menunjukkan tingkat kesalahan model dalam menentukan posisi bounding box selama training. Nilai ini belum terlalu kecil karena eksperimen lokal hanya dilakukan selama 1 epoch.
6. Train cls loss sebesar `1.59063` menunjukkan bahwa kesalahan klasifikasi antar kelas pada fase training masih cukup besar. Hal ini wajar karena model belum banyak belajar akibat jumlah epoch yang sangat sedikit.
7. Train dfl loss sebesar `1.01296` menunjukkan bahwa kualitas regresi bounding box masih dapat diperbaiki. DFL loss berkaitan dengan ketelitian model dalam memprediksi koordinat objek.
8. Val box loss sebesar `0.64034` menunjukkan kesalahan posisi bounding box pada data validasi sedikit lebih baik dibanding data training. Hal ini bisa terjadi karena distribusi sampel validasi pada eksperimen awal relatif mirip dengan data training.
9. Val cls loss sebesar `1.44758` menunjukkan bahwa kesalahan klasifikasi pada validasi masih cukup tinggi, meskipun sedikit lebih rendah dibanding training. Ini menandakan model mulai mengenali pola kelas, namun masih memerlukan training lebih lanjut.
10. Val dfl loss sebesar `0.96398` menunjukkan bahwa kualitas prediksi lokasi box pada validasi sudah cukup baik, tetapi belum optimal.

Secara umum, matriks evaluasi eksperimen lokal menunjukkan bahwa model telah mampu mendeteksi objek dengan sangat baik sejak tahap awal. Namun, nilai loss yang masih relatif tinggi memperlihatkan bahwa model belum sepenuhnya konvergen. Oleh karena itu, eksperimen ini lebih tepat diposisikan sebagai bukti bahwa pipeline training berhasil berjalan, sedangkan performa utama yang lebih layak dijadikan acuan adalah hasil eksperimen Google Colab 10 epoch dengan pemisahan data training dan validasi yang lebih baik.

## 4.6 Visualisasi Hasil Penelitian

Berikut adalah visualisasi yang dihasilkan dari folder `/Users/rendioktavian/rendy/test_kematangan/runs/detect/runs/apple_ripeness/train-6`.

### 4.6.1 Grafik hasil training

Gambar berikut menunjukkan perkembangan loss dan metrik evaluasi selama proses training:

![Grafik Hasil Training](</Users/rendioktavian/rendy/test_kematangan/runs/detect/runs/apple_ripeness/train-6/results.png>)

Gambar 4.1 Grafik hasil training YOLOv8 pada eksperimen lokal.

Interpretasi grafik hasil training adalah sebagai berikut:

1. Grafik loss menunjukkan kecenderungan penurunan error selama proses pelatihan, yang berarti model mulai menyesuaikan bobotnya terhadap pola data.
2. Nilai `train/box_loss`, `train/cls_loss`, dan `train/dfl_loss` menggambarkan kesalahan model pada data training. Semakin kecil nilainya, semakin baik kemampuan model dalam mendeteksi lokasi dan kelas objek.
3. Nilai `val/box_loss`, `val/cls_loss`, dan `val/dfl_loss` menggambarkan performa model pada data validasi. Jika nilainya ikut menurun atau tetap stabil, maka model cenderung memiliki generalisasi yang baik.
4. Perbedaan antara kurva training dan validasi perlu diperhatikan. Jika loss training turun tetapi loss validasi naik tajam, maka model berpotensi mengalami overfitting.
5. Pada eksperimen lokal ini, hasil grafik lebih berfungsi sebagai indikator awal bahwa pipeline training berjalan dengan baik, bukan sebagai dasar utama evaluasi akhir.

### 4.6.2 Confusion matrix

Confusion matrix digunakan untuk melihat distribusi prediksi model terhadap kelas aktual.

![Confusion Matrix](</Users/rendioktavian/rendy/test_kematangan/runs/detect/runs/apple_ripeness/train-6/confusion_matrix.png>)

Gambar 4.2 Confusion matrix hasil evaluasi eksperimen lokal.

Berikut adalah versi confusion matrix yang telah dinormalisasi:

![Confusion Matrix Normalized](</Users/rendioktavian/rendy/test_kematangan/runs/detect/runs/apple_ripeness/train-6/confusion_matrix_normalized.png>)

Gambar 4.3 Confusion matrix ternormalisasi hasil evaluasi eksperimen lokal.

Interpretasi confusion matrix adalah sebagai berikut:

1. Baris pada confusion matrix merepresentasikan kelas sebenarnya, sedangkan kolom merepresentasikan kelas hasil prediksi model.
2. Nilai yang tinggi pada diagonal utama menunjukkan bahwa model berhasil mengklasifikasikan objek ke kelas yang benar.
3. Nilai di luar diagonal menunjukkan kesalahan klasifikasi, yaitu objek dari satu kelas diprediksi sebagai kelas lain.
4. Pada penelitian ini, confusion matrix yang dominan pada diagonal menunjukkan bahwa model memiliki kemampuan klasifikasi yang baik antar kelas buah.
5. Confusion matrix ternormalisasi membantu melihat proporsi kesalahan secara relatif pada setiap kelas, sehingga lebih mudah untuk mengetahui kelas mana yang paling sering tertukar.
6. Jika terdapat kebingungan antar kelas seperti `overripe_apple` dan `ripe_apple`, maka hal tersebut dapat mengindikasikan bahwa karakter visual antar kelas cukup mirip.

### 4.6.3 Kurva evaluasi

Kurva berikut memberikan gambaran hubungan antara precision, recall, F1-score, dan confidence threshold.

![Precision Recall Curve](</Users/rendioktavian/rendy/test_kematangan/runs/detect/runs/apple_ripeness/train-6/BoxPR_curve.png>)

Gambar 4.4 Kurva Precision-Recall.

![Precision Curve](</Users/rendioktavian/rendy/test_kematangan/runs/detect/runs/apple_ripeness/train-6/BoxP_curve.png>)

Gambar 4.5 Kurva Precision terhadap confidence threshold.

![Recall Curve](</Users/rendioktavian/rendy/test_kematangan/runs/detect/runs/apple_ripeness/train-6/BoxR_curve.png>)

Gambar 4.6 Kurva Recall terhadap confidence threshold.

![F1 Curve](</Users/rendioktavian/rendy/test_kematangan/runs/detect/runs/apple_ripeness/train-6/BoxF1_curve.png>)

Gambar 4.7 Kurva F1-score terhadap confidence threshold.

Interpretasi kurva evaluasi adalah sebagai berikut:

1. Kurva Precision-Recall menunjukkan hubungan antara precision dan recall pada berbagai confidence threshold. Semakin luas area di bawah kurva, semakin baik performa model.
2. Kurva Precision menunjukkan perubahan precision saat threshold confidence dinaikkan. Biasanya, precision meningkat ketika threshold diperketat karena model menjadi lebih selektif.
3. Kurva Recall menunjukkan perubahan recall saat threshold confidence dinaikkan. Umumnya recall menurun jika threshold terlalu tinggi karena sebagian objek valid tidak lagi lolos prediksi.
4. Kurva F1-score membantu menentukan titik keseimbangan terbaik antara precision dan recall.
5. Dalam aplikasi deteksi kematangan buah, pemilihan threshold confidence penting karena threshold yang terlalu rendah dapat meningkatkan false positive, sedangkan threshold terlalu tinggi dapat menyebabkan objek buah tidak terdeteksi.

### 4.6.4 Distribusi label dan sampel data

Distribusi label dataset yang digunakan dapat dilihat pada gambar berikut:

![Distribusi Label](</Users/rendioktavian/rendy/test_kematangan/runs/detect/runs/apple_ripeness/train-6/labels.jpg>)

Gambar 4.8 Distribusi label dataset.

Contoh batch data training:

![Train Batch 0](</Users/rendioktavian/rendy/test_kematangan/runs/detect/runs/apple_ripeness/train-6/train_batch0.jpg>)

Gambar 4.9 Contoh batch training pertama.

![Train Batch 1](</Users/rendioktavian/rendy/test_kematangan/runs/detect/runs/apple_ripeness/train-6/train_batch1.jpg>)

Gambar 4.10 Contoh batch training kedua.

Interpretasi gambar distribusi label dan batch training:

1. Gambar distribusi label memperlihatkan sebaran kelas dan posisi anotasi objek pada dataset.
2. Jika distribusi antar kelas terlalu timpang, model dapat cenderung lebih baik pada kelas yang jumlah datanya lebih banyak.
3. Contoh batch training memperlihatkan bagaimana model menerima data beserta anotasi bounding box pada saat pelatihan.
4. Visualisasi ini penting untuk memastikan bahwa label dataset sudah sesuai dan tidak terjadi kesalahan anotasi yang besar.

### 4.6.5 Contoh hasil validasi

Berikut contoh gambar validasi dengan label ground truth dan hasil prediksi model:

![Validation Labels](</Users/rendioktavian/rendy/test_kematangan/runs/detect/runs/apple_ripeness/train-6/val_batch0_labels.jpg>)

Gambar 4.11 Contoh ground truth pada data validasi.

![Validation Prediction](</Users/rendioktavian/rendy/test_kematangan/runs/detect/runs/apple_ripeness/train-6/val_batch0_pred.jpg>)

Gambar 4.12 Contoh hasil prediksi pada data validasi.

Interpretasi contoh hasil validasi:

1. Gambar ground truth menunjukkan posisi dan kelas objek sesuai anotasi manual dataset.
2. Gambar prediksi menunjukkan hasil deteksi model setelah training.
3. Kesesuaian antara ground truth dan hasil prediksi menunjukkan bahwa model telah mampu mengenali objek dan menentukan kelasnya dengan baik.
4. Jika terdapat perbedaan posisi box atau salah klasifikasi, maka hal tersebut menjadi indikasi area yang masih perlu ditingkatkan pada model atau dataset.

# BAB V PENUTUP

## 5.1 Kesimpulan

Berdasarkan hasil penelitian, model YOLOv8 varian `yolov8n` mampu mendeteksi objek buah dengan performa sangat baik pada dataset yang digunakan. Setelah training selama 10 epoch, model memperoleh precision 0.9951, recall 0.9961, mAP50 0.9922, dan mAP50-95 0.8769.

Pendekatan analisis dominasi warna merah juga dapat digunakan untuk memperkirakan tingkat kematangan apel pada area hasil deteksi. Dengan demikian, kombinasi YOLOv8 dan analisis warna menunjukkan potensi yang baik untuk mendukung sistem identifikasi kematangan buah secara otomatis.

Namun, penelitian ini masih memiliki keterbatasan karena dataset belum difokuskan khusus pada apel dan belum memiliki data test terpisah. Oleh karena itu, hasil penelitian ini perlu dikembangkan lebih lanjut agar lebih kuat secara metodologis.

## 5.2 Saran

Saran untuk penelitian selanjutnya:

1. Menggunakan dataset yang hanya berisi kelas apel.
2. Menambahkan data test yang benar-benar terpisah.
3. Membandingkan performa `yolov8n` dengan `yolov8s` atau `yolov8m`.
4. Menambahkan fitur lain selain warna, seperti tekstur atau tingkat kecerahan.
5. Menguji model pada citra dunia nyata di luar dataset Roboflow.

# Daftar Pustaka

1. Jocher, G., dkk. Ultralytics YOLO Documentation. Tersedia pada: https://docs.ultralytics.com/
2. Roboflow Universe. Apple Ripeness Detection Dataset. Tersedia pada: https://universe.roboflow.com/test1fruitrec/apple-ripeness-detection/dataset/1
3. Redmon, J., Divvala, S., Girshick, R., dan Farhadi, A. 2016. You Only Look Once: Unified, Real-Time Object Detection. arXiv preprint arXiv:1506.02640.
4. Ultralytics. Ultralytics GitHub Repository. Tersedia pada: https://github.com/ultralytics/ultralytics
