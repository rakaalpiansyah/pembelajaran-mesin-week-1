from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from collections import Counter
from rembg import remove
from sklearn.cluster import KMeans

output_file = Path(__file__).with_name("1237050112.png")
if not output_file.is_file():
    import gdown

    print("Sedang mengunduh gambar...")
    url = "https://drive.google.com/uc?id=1hxCYKcD8MP60rb_jwtCgA7X0-ZCHbamA"
    if not gdown.download(url, str(output_file), quiet=True):
        raise RuntimeError("Gambar gagal diunduh. Letakkan 1237050112.png di samping tugas1.py.")

print("Memproses penghapusan background...")
img_asli = Image.open(output_file)
img_tanpa_bg = remove(img_asli)

# --- 2. Analisis Warna Dominan ---
print("\n--- Analisis Warna Dominan Menggunakan K-Means ---")

pixel_data = np.array(img_tanpa_bg)
pixels_list = pixel_data.reshape(-1, 4)
cat_pixels = pixels_list[pixels_list[:, 3] > 0][:, :3]

n_colors = 10
kmeans = KMeans(n_clusters=n_colors, random_state=42, n_init=10).fit(cat_pixels)
dominant_colors = kmeans.cluster_centers_.astype(int)
color_counts = np.unique(kmeans.labels_, return_counts=True)[1]

print(f"\n{n_colors} warna paling dominan pada kucing dan proporsinya:")
for color, count in zip(dominant_colors, color_counts):
    print(f"Warna {color}: {count} pixels")

# --- 3. Visualisasi Hasil Analisis ---
# Catatan: Saat jendela grafik terbuka, kamu harus menutupnya (klik tombol X) 
# agar program bisa melanjutkan ke grafik berikutnya.

# 3.a. Menampilkan Palet Warna Dominan
print("\n--- 3.a. Palet Warna Dominan Kucing (Tutup jendela grafik untuk lanjut) ---")
plt.figure(figsize=(8, 2))
plt.imshow([dominant_colors], aspect='auto')
plt.title('Palet Warna Dominan')
plt.axis('off')
plt.show()

# 3.b. Grafik Proporsi Warna Dominan (Pie Chart)
print("\n--- 3.b. Grafik Proporsi Warna Dominan (Tutup jendela grafik untuk lanjut) ---")
plot_colors = dominant_colors / 255.0

plt.figure(figsize=(10, 8))
plt.pie(color_counts, labels=[f'RGB {tuple(c)}' for c in dominant_colors],
        colors=plot_colors, autopct='%1.1f%%', startangle=140,
        wedgeprops={'edgecolor': 'white'})
plt.title(f'Proporsi {n_colors} Warna Dominan pada Kucing')
plt.axis('equal')
plt.show()

# 3.c. Gambar Asli dan Tanpa Background
print("\n--- 3.c. Gambar Asli dan Hasil Tanpa Background (Tutup jendela grafik untuk lanjut) ---")
fig, axes = plt.subplots(1, 2, figsize=(12, 6))

axes[0].imshow(img_asli)
axes[0].set_title("Gambar Asli")
axes[0].axis('off')

axes[1].imshow(img_tanpa_bg)
axes[1].set_title("Gambar Kucing Tanpa Background")
axes[1].axis('off')

plt.show()

# --- 4. Histogram Kanal RGB Standar dari Kode Asli ---
print("\n--- 4. Grafik Histogram Kanal Warna (RGB) ---")
r_channel = cat_pixels[:, 0]
g_channel = cat_pixels[:, 1]
b_channel = cat_pixels[:, 2]

plt.figure(figsize=(10, 5))
plt.hist(r_channel, bins=256, color='red', alpha=0.5, label='Merah')
plt.hist(g_channel, bins=256, color='green', alpha=0.5, label='Hijau')
plt.hist(b_channel, bins=256, color='blue', alpha=0.5, label='Biru')
plt.title('Histogram Kanal Warna (RGB) pada Objek Kucing')
plt.xlabel('Intensitas Warna (0-255)')
plt.ylabel('Jumlah Pixel')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()