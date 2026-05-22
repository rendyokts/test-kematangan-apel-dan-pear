# Rangkuman hasil training YOLOv8

Dokumen ini merangkum output command berikut:

```bash
python3 test_kematangan.py train \
  --data data_apple_example.yaml \
  --model yolov8n.pt \
  --epochs 1
```

## 1. Lingkungan training

Bagian awal log:

```text
Ultralytics 8.4.41
Python-3.14.3
torch-2.11.0
CPU (Apple M3)
```

Artinya:
- Training dijalankan dengan Ultralytics YOLOv8 versi `8.4.41`.
- Python yang digunakan adalah `3.14.3`.
- Framework deep learning yang dipakai adalah `PyTorch 2.11.0`.
- Proses training berjalan di `CPU`, bukan GPU.

Dampaknya:
- Training akan tetap berjalan, tetapi lebih lambat dibanding GPU.
- Untuk dataset kecil masih cukup layak, tetapi untuk banyak epoch waktu training bisa cukup lama.

## 2. Konfigurasi training

Beberapa parameter penting dari log:

- `data=data_apple_example.yaml`
  File dataset config yang dipakai.

- `model=yolov8n.pt`
  Model awal yang dipakai adalah YOLOv8 nano, yaitu versi paling ringan.

- `epochs=1`
  Model hanya dilatih selama 1 putaran penuh pada seluruh dataset training.

- `imgsz=640`
  Ukuran gambar input yang dipakai saat training adalah `640x640`.

- `batch=16`
  Dalam satu langkah training, model memproses 16 gambar sekaligus.

## 3. Arsitektur model

Bagian ini:

```text
Overriding model.yaml nc=80 with nc=4
```

berarti model YOLO awalnya disiapkan untuk 80 kelas standar, lalu diubah menjadi 4 kelas sesuai dataset Anda:

- `overripe_apple`
- `overripe_pear`
- `ripe_apple`
- `ripe_pear`

Ringkasan model:

```text
Model summary: 130 layers, 3,011,628 parameters, 8.2 GFLOPs
```

Artinya:
- Model memiliki 130 layer.
- Total parameter sekitar 3 juta.
- Kompleksitas komputasi sekitar 8.2 GFLOPs.

Ini termasuk model yang relatif ringan.

## 4. Bobot pretrained

Bagian:

```text
Transferred 319/355 items from pretrained weights
```

artinya sebagian besar bobot awal dari model pretrained `yolov8n.pt` berhasil dipakai kembali.

Manfaatnya:
- Training bisa lebih cepat konvergen.
- Model tidak mulai belajar dari nol.

## 5. Pembacaan dataset

Bagian ini menunjukkan dataset berhasil terbaca:

```text
train ... 1200 images
val ... 1200 images
```

Artinya:
- Training memakai `1200` gambar.
- Validasi juga memakai `1200` gambar.

Tetapi pada kasus Anda, `val` diarahkan ke folder yang sama dengan `train`.

Ini sangat penting:
- Hasil validasi menjadi terlalu bagus.
- Metrik tidak mencerminkan kemampuan model pada data baru.
- Jadi hasil ini hanya menunjukkan training berhasil berjalan, bukan bukti akurasi riil di lapangan.

## 6. Optimizer otomatis

Bagian:

```text
optimizer=auto
optimizer: AdamW(lr=0.00125, momentum=0.9)
```

artinya Ultralytics memilih optimizer secara otomatis dan memutuskan memakai `AdamW`.

Ini juga berarti:
- nilai `lr0` default tidak dipakai secara langsung
- learning rate dan momentum dipilih otomatis oleh sistem

## 7. Proses training

Bagian:

```text
Starting training for 1 epochs...
```

Lalu hasil epoch:

```text
1/1
box_loss = 0.7085
cls_loss = 1.591
dfl_loss = 1.013
```

Arti metrik loss:
- `box_loss`: error pada prediksi posisi bounding box.
- `cls_loss`: error pada klasifikasi kelas objek.
- `dfl_loss`: error tambahan untuk kualitas prediksi lokasi box.

Secara umum:
- Semakin kecil loss, biasanya semakin baik.
- Karena ini baru `1 epoch`, angka loss masih wajar kalau belum terlalu kecil.

## 8. Hasil evaluasi

Hasil utama:

```text
all   Images=1200   Instances=1800   P=0.989   R=0.992   mAP50=0.991   mAP50-95=0.828
```

Arti metrik:
- `P` atau Precision = `0.989`
  Dari semua deteksi yang diprediksi model, hampir semuanya benar.

- `R` atau Recall = `0.992`
  Hampir semua objek yang seharusnya terdeteksi berhasil ditemukan model.

- `mAP50 = 0.991`
  Akurasi deteksi sangat tinggi pada threshold IoU 0.50.

- `mAP50-95 = 0.828`
  Ini metrik yang lebih ketat dan biasanya lebih realistis. Nilainya masih bagus.

Per kelas:

- `overripe_apple`: mAP50 `0.995`, mAP50-95 `0.853`
- `overripe_pear`: mAP50 `0.980`, mAP50-95 `0.762`
- `ripe_apple`: mAP50 `0.995`, mAP50-95 `0.841`
- `ripe_pear`: mAP50 `0.995`, mAP50-95 `0.857`

## 9. Kecepatan

Bagian:

```text
Speed: 0.3ms preprocess, 97.8ms inference, 0.6ms postprocess per image
```

Artinya rata-rata per gambar:
- preprocessing sangat cepat
- inferensi sekitar `97.8 ms`
- postprocessing sekitar `0.6 ms`

Secara kasar, inference sekitar 10 gambar per detik pada kondisi ini.

## 10. File hasil

Model hasil training disimpan di:

```text
runs/detect/runs/apple_ripeness/train-6/weights/last.pt
runs/detect/runs/apple_ripeness/train-6/weights/best.pt
```

Perbedaannya:
- `last.pt` = bobot pada epoch terakhir
- `best.pt` = bobot dengan hasil evaluasi terbaik selama training

Untuk inferensi biasanya gunakan `best.pt`.

## 11. Kesimpulan

Training berhasil dijalankan dengan baik dan model berhasil belajar mendeteksi 4 kelas pada dataset.

Namun ada catatan sangat penting:
- `val` menggunakan data yang sama dengan `train`
- karena itu skor seperti `Precision 0.989`, `Recall 0.992`, dan `mAP50 0.991` cenderung terlalu optimistis
- hasil ini belum bisa dianggap sebagai performa nyata pada data baru

## 12. Rekomendasi berikutnya

- Buat split dataset yang benar: `train`, `valid`, dan jika perlu `test`.
- Latih ulang model setelah folder `valid` benar-benar terpisah dari `train`.
- Jika fokus Anda hanya apel, pertimbangkan menyaring dataset agar hanya menyisakan kelas apel.
- Setelah itu baru lakukan inferensi dengan `best.pt` untuk pengujian gambar baru.

## Ringkasan singkat

- Training YOLOv8 berhasil dijalankan selama `1 epoch`.
- Model yang dipakai adalah `yolov8n.pt`.
- Dataset memiliki `4 kelas`.
- Metrik evaluasi terlihat sangat tinggi.
- Hasil validasi belum reliabel karena `val` masih memakai data `train`.
- File model terbaik tersimpan pada folder `weights/best.pt`.
