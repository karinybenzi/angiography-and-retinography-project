import cv2
import numpy as np
import matplotlib.pyplot as plt
from tkinter import Tk
from tkinter.filedialog import askopenfilename

# ----------------------------------------------------------
# 1. SELECIONAR IMAGENS MANUALMENTE
# ----------------------------------------------------------

Tk().withdraw()  # esconder janela principal

print("Selecione a Imagem 1 (Base)")
img1_path = askopenfilename()

print("Selecione a Imagem 2 (Template)")
img2_path = askopenfilename()

if not img1_path or not img2_path:
    raise ValueError("Você não selecionou uma das imagens.")

# ----------------------------------------------------------
# 2. LEITURA
# ----------------------------------------------------------

img1 = cv2.imread(img1_path, cv2.IMREAD_GRAYSCALE)
img2 = cv2.imread(img2_path, cv2.IMREAD_GRAYSCALE)

if img1 is None or img2 is None:
    raise ValueError("Erro ao carregar uma das imagens.")

img1 = img1.astype(np.float32) / 255.0
img2 = img2.astype(np.float32) / 255.0

# ----------------------------------------------------------
# 3. AJUSTAR TAMANHO SE NECESSÁRIO
# ----------------------------------------------------------

if img2.shape[0] > img1.shape[0] or img2.shape[1] > img1.shape[1]:
    img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))

# ----------------------------------------------------------
# 4. CROSS-CORRELATION
# ----------------------------------------------------------

corr = cv2.matchTemplate(img1, img2, cv2.TM_CCORR_NORMED)

min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(corr)

print(f"\nCorrelação máxima: {max_val:.4f}")
print(f"Melhor alinhamento encontrado em (x, y): {max_loc}")

# ----------------------------------------------------------
# 5. VISUALIZAÇÃO
# ----------------------------------------------------------

plt.figure(figsize=(14, 5))

plt.subplot(1, 3, 1)
plt.title("Imagem 1 (Base)")
plt.imshow(img1, cmap="gray")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.title("Imagem 2 (Template)")
plt.imshow(img2, cmap="gray")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.title("Mapa de Correlação")
plt.imshow(corr, cmap="jet")
plt.colorbar(label="Nível de correlação")
plt.scatter(max_loc[0], max_loc[1], color="white", s=100, marker="x")
plt.axis("off")

plt.tight_layout()
plt.savefig("Figura3_mapa_correlacao.png", dpi=300)
plt.show()