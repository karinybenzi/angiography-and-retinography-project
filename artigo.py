import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim
from skimage.filters import sobel
from scipy.stats import pearsonr
from sklearn.metrics import mutual_info_score
import os

# =========================
# CAMINHO DA IMAGEM — CORRIGIDO
# =========================
IMG_PATH = r"C:\Users\Kariny\Downloads\MARIA ELENA JORGE DA SILVA_4_RET_COLORIDA_2.BMP"

OUT_DIR = "results_artigo"
os.makedirs(OUT_DIR, exist_ok=True)

# =========================
# VERIFICAÇÃO
# =========================
if not os.path.exists(IMG_PATH):
    raise FileNotFoundError("Imagem não encontrada — verifique o caminho")

# =========================
# LOAD
# =========================
rgb = cv2.imread(IMG_PATH)
rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)

gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
R = rgb[:,:,0]
G = rgb[:,:,1]
B = rgb[:,:,2]

images = {
    "gray": gray,
    "R": R,
    "G": G,
    "B": B
}

# =========================
# FUNÇÕES DISTORÇÃO
# =========================
def rotate(img, angle):
    h,w = img.shape
    M = cv2.getRotationMatrix2D((w//2,h//2), angle, 1)
    return cv2.warpAffine(img, M, (w,h))

def blur(img, k):
    return cv2.GaussianBlur(img,(k,k),0)

def noise(img, sigma):
    n = np.random.normal(0,sigma,img.shape)
    return np.clip(img+n,0,255).astype(np.uint8)

# =========================
# GERAR DISTORÇÕES
# =========================
distorted = {}

for name,img in images.items():

    for ang in [5,10,15]:
        distorted[f"{name}_rot{ang}"] = rotate(img, ang)

    for k in [3,7]:
        distorted[f"{name}_blur{k}"] = blur(img, k)

    for s in [5,15]:
        distorted[f"{name}_noise{s}"] = noise(img, s)

# salvar imagens
for k,img in {**images, **distorted}.items():
    cv2.imwrite(f"{OUT_DIR}/{k}.png", img)

# =========================
# MÉTRICAS
# =========================
def mse(a,b):
    return np.mean((a-b)**2)

def ncc(a,b):
    return pearsonr(a.flatten(),b.flatten())[0]

def mutual_info(a,b):
    return mutual_info_score(a.flatten(),b.flatten())

def grad_corr(a,b):
    ga = sobel(a)
    gb = sobel(b)
    return pearsonr(ga.flatten(), gb.flatten())[0]

def edge_overlap(a,b):
    ea = sobel(a)>0.05
    eb = sobel(b)>0.05
    return np.sum(ea & eb)/np.sum(ea | eb)

metrics_names = ["MSE","SSIM","NCC","MI","GradCorr","EdgeOverlap"]

# =========================
# PARES
# =========================
pairs=[]

# mesma estrutura
for base in ["gray","R","G","B"]:
    for dname,dimg in distorted.items():
        if dname.startswith(base):
            pairs.append((base,dname,images[base],dimg,"same"))

# diferente estrutura
pairs += [
    ("R","G",R,G,"different"),
    ("R","B",R,B,"different"),
    ("G","B",G,B,"different"),
    ("gray","R",gray,R,"different"),
]

# =========================
# CALCULAR RESULTADOS
# =========================
rows=[]

for n1,n2,i1,i2,label in pairs:
    rows.append({
        "img1":n1,
        "img2":n2,
        "class":label,
        "MSE":mse(i1,i2),
        "SSIM":ssim(i1,i2),
        "NCC":ncc(i1,i2),
        "MI":mutual_info(i1,i2),
        "GradCorr":grad_corr(i1,i2),
        "EdgeOverlap":edge_overlap(i1,i2)
    })

df = pd.DataFrame(rows)
df.to_csv(f"{OUT_DIR}/metricas_completas.csv", index=False)

# =========================
# MÉDIAS
# =========================
means = df.groupby("class").mean(numeric_only=True)
means.to_csv(f"{OUT_DIR}/metricas_medias.csv")

# =========================
# MICHELSON
# =========================
summary=[]

for m in metrics_names:
    s = df[df["class"]=="same"][m].mean()
    d = df[df["class"]=="different"][m].mean()
    D = abs(s-d)/(s+d)
    summary.append([m,s,d,D])

summary_df = pd.DataFrame(summary,
    columns=["Metric","Same","Different","Michelson"])

summary_df.to_csv(f"{OUT_DIR}/michelson.csv", index=False)

# =========================
# GRÁFICOS ESTILO ARTIGO
# =========================

# BOX PLOTS
for m in metrics_names:
    plt.figure(figsize=(5,4))
    df.boxplot(column=m, by="class")
    plt.title(m)
    plt.suptitle("")
    plt.ylabel("Score")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/{m}_boxplot.png", dpi=300)
    plt.close()

# RANKING
plt.figure(figsize=(7,4))
plt.bar(summary_df["Metric"], summary_df["Michelson"])
plt.title("Discriminative Power (Michelson)")
plt.ylabel("Index")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/ranking_metricas.png", dpi=300)
plt.close()

print("\n✅ TUDO PRONTO")
print("Arquivos e gráficos em:", OUT_DIR)
