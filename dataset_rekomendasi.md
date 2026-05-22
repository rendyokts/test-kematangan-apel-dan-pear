# Dataset rekomendasi untuk kematangan apel

Berikut dataset yang relevan dan masing-masing memiliki lebih dari 100 gambar/data:

1. Roboflow - Apple Ripeness Detection
   Link: https://universe.roboflow.com/test1fruitrec/apple-ripeness-detection/dataset/1
   Ringkasan: 1200 total images, tersedia format YOLOv8.

2. Roboflow - Ripe Apple
   Link: https://universe.roboflow.com/fruits-ripeness/ripe-apple
   Ringkasan: 372 images, cocok untuk fokus apel matang.

3. Roboflow - Apple detection
   Link: https://universe.roboflow.com/yolov8-jlcsy/apple-detection-dusze
   Ringkasan: 107 images, cocok untuk pretraining/deteksi objek apel.

4. Kaggle - Fruit Ripeness: Unripe, Ripe, and Rotten
   Link: https://www.kaggle.com/datasets/leftin/fruit-ripeness-unripe-ripe-and-rotten
   Ringkasan: 41.9k files, ada folder apple pada kelas ripe, unripe, dan rotten.

5. Kaggle - Fruit Ripeness Object Detection Dataset
   Link: https://www.kaggle.com/datasets/killa92/fruit-ripeness-object-detection-dataset
   Ringkasan: dataset object detection dengan anotasi YOLO, mencakup red apples.

6. Kaggle - Fruit-Ripeness-Dataset
   Link: https://www.kaggle.com/datasets/asadullahprl/fruits-ripeness-classification-dataset
   Ringkasan: klasifikasi 5 buah, termasuk apple dengan 3 tingkat kematangan.

7. Kaggle - Fruit Image Dataset: 22 Classes
   Link: https://www.kaggle.com/datasets/mdsagorahmed/fruit-image-dataset-22-classes
   Ringkasan: 8713 files, mencakup ripe dan unripe fruits.

Catatan:
- Kalau target utama Anda benar-benar hanya apel merah, pilihan paling praktis adalah gabungkan dataset nomor 1 dan 2.
- Kalau Anda ingin model lebih stabil terhadap background dan variasi pencahayaan, tambahkan dataset nomor 4 atau 5.
- Untuk YOLOv8, usahakan semua label diseragamkan menjadi kelas yang Anda butuhkan, misalnya `apple`, `matang`, `belum_matang`, atau `setengah_matang`.
