import cv2
import matplotlib.pyplot as plt
import numpy as np

image_path = '/Users/rendioktavian/rendy/test_kematangan/stock-vector-set-of-exotic-flora-and-fauna-in-cartoon-style-isolated-on-white-vector-illustration-of-colorful-598543919.jpg'
iamge_asli = cv2.imread(image_path)

image_rgb = cv2.cvtColor(iamge_asli, cv2.COLOR_BGR2RGB)

red_channel = image_rgb[:, :, 0]
green_channel = image_rgb[:, :, 1]
blue_channel = image_rgb[:, :, 2]

hist_red = cv2.calcHist([red_channel], [0], None, [256], [0, 256])
hist_green = cv2.calcHist([green_channel], [0], None, [256], [0, 256])
hist_blue = cv2.calcHist([blue_channel], [0], None, [256], [0, 256])

plt.figure(figsize=(8,8))

plt.subplot(2, 2, 1)
plt.imshow(image_rgb)
plt.title('Citra asli')
plt.axis('off')

plt.subplot(2, 2, 2)
plt.plot(hist_red, color='r')
plt.title('Histogram channel merah')
plt.xlabel('Intensitas piksel')
plt.ylabel('Jumlah piksel')

plt.subplot(2, 2, 3)
plt.plot(hist_green, color='g')
plt.title('Histogram channel hijau')
plt.xlabel('Intensitas piksel')
plt.ylabel('Jumlah piksel')

plt.subplot(2, 2, 4)
plt.plot(hist_blue, color='b')
plt.title('Histogram channel biru')
plt.xlabel('Intensitas piksel')
plt.ylabel('Jumlah piksel')

plt.tight_layout()
plt.show()
