import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# ============================
# 1) Caminhos das imagens
# ============================
img1_path = r"C:\Users\Kariny\Downloads\SILVAM_010-esta.jpg"
img2_path = r"C:\Users\Kariny\Downloads\MARIA ELENA JORGE DA SILVA_4_RET_COLORIDA_2.BMP"

# ============================
# 2) Carregar imagens
# ============================
img1 = cv2.imread(img1_path)
img2 = cv2.imread(img2_path)

if img1 is None:
    raise FileNotFoundError(f"Imagem não encontrada: {img1_path}")
if img2 is None:
    raise FileNotFoundError(f"Imagem não encontrada: {img2_path}")

# Converter BGR → RGB
img1 = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)
img2 = cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)

# Redimensionar img2 para o tamanho da img1
h, w = img1.shape[:2]
img2 = cv2.resize(img2, (w, h))

# Pasta saída
out_dir = os.getcwd()
def save_img(name, rgb_img):
    bgr = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(os.path.join(out_dir, name), bgr)

# ============================
# Função de sobreposição
# ============================
def overlay(a, b, alpha=0.5):
    return cv2.addWeighted(a, alpha, b, 1-alpha, 0)

# ============================
# 3) Sobreposição original
# ============================
sobreposta1 = overlay(img1, img2)

# ============================
# 4) RUÍDO AUMENTADO (σ ≈ 80)
# ============================
ruido_intenso1 = np.random.normal(0, 80, img1.shape).astype(np.uint8)
img1_ruido = cv2.add(img1, ruido_intenso1)
sobreposta_ruido1 = overlay(img1_ruido, img2)

ruido_intenso2 = np.random.normal(0, 80, img2.shape).astype(np.uint8)
img2_ruido = cv2.add(img2, ruido_intenso2)
sobreposta_ruido2 = overlay(img1, img2_ruido)

# ============================
# 5) DISTORÇÃO AUMENTADA (80–150 px)
# ============================
rows, cols = img1.shape[:2]

# img1 distorcida
pts1 = np.float32([[0,0], [cols-1,0], [0,rows-1]])
pts2 = np.float32([[120,100], [cols-150,80], [100,rows-120]])  
M1 = cv2.getAffineTransform(pts1, pts2)
img1_distorcida = cv2.warpAffine(img1, M1, (cols, rows))
sobreposta_dist1 = overlay(img1_distorcida, img2)

# img2 distorcida
pts2b = np.float32([[80,200], [cols-120,150], [150,rows-200]])
M2 = cv2.getAffineTransform(pts1, pts2b)
img2_distorcida = cv2.warpAffine(img2, M2, (cols, rows))
sobreposta_dist2 = overlay(img1, img2_distorcida)

# ============================
# 6) DESLOCAMENTO AUMENTADO (120–200 px)
# ============================
dx, dy = 150, 180     # deslocamento forte
M_shift1 = np.float32([[1, 0, dx], [0, 1, dy]])
img1_shift = cv2.warpAffine(img1, M_shift1, (cols, rows))
sobreposta_shift1 = overlay(img1_shift, img2)

dx2, dy2 = -200, 130
M_shift2 = np.float32([[1, 0, dx2], [0, 1, dy2]])
img2_shift = cv2.warpAffine(img2, M_shift2, (cols, rows))
sobreposta_shift2 = overlay(img1, img2_shift)

# ============================
# 7) Exibir tudo no Matplotlib
# ============================
plt.figure(figsize=(18, 16))

plt.subplot(4, 3, 1); plt.imshow(img1); plt.title("Imagem 1 Original"); plt.axis("off")
plt.subplot(4, 3, 2); plt.imshow(img2); plt.title("Imagem 2 Original"); plt.axis("off")
plt.subplot(4, 3, 3); plt.imshow(sobreposta1); plt.title("Sobreposição Original"); plt.axis("off")

plt.subplot(4, 3, 4); plt.imshow(img1_ruido); plt.title("Img1 com Ruído Intenso"); plt.axis("off")
plt.subplot(4, 3, 5); plt.imshow(sobreposta_ruido1); plt.title("Overlay com Ruído em Img1"); plt.axis("off")
plt.subplot(4, 3, 6); plt.imshow(sobreposta_ruido2); plt.title("Overlay com Ruído em Img2"); plt.axis("off")

plt.subplot(4, 3, 7); plt.imshow(img1_distorcida); plt.title("Img1 Distorcida (Fortemente)"); plt.axis("off")
plt.subplot(4, 3, 8); plt.imshow(sobreposta_dist1); plt.title("Overlay Img1 Distorcida"); plt.axis("off")
plt.subplot(4, 3, 9); plt.imshow(sobreposta_dist2); plt.title("Overlay Img2 Distorcida"); plt.axis("off")

plt.subplot(4, 3, 10); plt.imshow(img1_shift); plt.title("Img1 Deslocada (150,180)"); plt.axis("off")
plt.subplot(4, 3, 11); plt.imshow(sobreposta_shift1); plt.title("Overlay Img1 Deslocada"); plt.axis("off")
plt.subplot(4, 3, 12); plt.imshow(sobreposta_shift2); plt.title("Overlay Img2 Deslocada"); plt.axis("off")

plt.tight_layout()
plt.show()
