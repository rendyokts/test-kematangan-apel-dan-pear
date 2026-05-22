# Penjelasan `epochs` pada training YOLOv8

`epochs` adalah jumlah berapa kali model membaca seluruh data training dari awal sampai akhir selama proses pelatihan.

Contoh sederhana:
- Jika dataset berisi 1200 gambar dan `epochs=1`, model melihat 1200 gambar itu satu kali.
- Jika `epochs=50`, model mengulang proses belajar pada dataset yang sama sebanyak 50 kali.

## Fungsi `epochs`

`epochs` mengatur lama proses belajar model. Semakin besar nilainya, semakin banyak kesempatan model untuk menyesuaikan bobotnya berdasarkan data training.

## Dampaknya

- `epochs` terlalu kecil:
  Model belum sempat belajar pola dengan cukup baik, sehingga akurasi biasanya masih rendah.

- `epochs` terlalu besar:
  Model bisa mengalami overfitting, yaitu terlalu hafal data training dan performanya menurun saat diuji pada data baru.

## Pada kasus Anda

Saat menjalankan:

```bash
python3 test_kematangan.py train --data data_apple_example.yaml --model yolov8n.pt --epochs 50
```

artinya model YOLOv8 akan dilatih selama 50 putaran penuh terhadap seluruh gambar di dataset training.

## Ringkasan singkat

- `epochs` = jumlah pengulangan proses belajar pada seluruh dataset training.
- Nilai besar membuat model belajar lebih lama, tetapi tidak selalu lebih baik.
- Nilai yang terlalu kecil menyebabkan model belum matang.
- Nilai yang terlalu besar bisa menyebabkan overfitting.
- Untuk dataset kecil sampai menengah, `50` epoch sering dipakai sebagai titik awal.
