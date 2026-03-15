import cv2
import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity as ssim
from skimage.filters import sobel
from scipy.stats import pearsonr
from sklearn.metrics import mutual_info_score
import matplotlib.pyplot as plt
import os

# -----------------------------
# CONFIG
# -----------------------------
IMG_PATH = r"C:\Users\Kariny\Downloads\MARIA ELENA JORGE DA SILVA_4_RET_COLORIDA_2 (1).BMP"
OUT_DIR = "output_images"
os.makedirs(OUT_DIR, exist_ok=True)

print("Carregando imagem...")

rgb = cv2.imread(IMG_PATH)
if rgb is None:
    raise ValueError("Imagem não encontrada")

rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)

gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
R = rgb[:,:,0]
G = rgb[:,:,1]
B = rgb[:,:,2]

images = {"gray":gray,"R":R,"G":G,"B":B}

# -----------------------------
# Distortions
# -----------------------------
def rotate(img, angle):
    h,w = img.shape
    M = cv2.getRotationMatrix2D((w//2,h//2), angle, 1)
    return cv2.warpAffine(img, M, (w,h))

def blur(img, k):
    return cv2.GaussianBlur(img,(k,k),0)

def noise(img, sigma):
    n = np.random.normal(0,sigma,img.shape)
    return np.clip(img+n,0,255).astype(np.uint8)

print("Gerando distorções...")

distorted = {}

for name,img in images.items():
    for ang in [5,10,15,20]:
        distorted[f"{name}_rot{ang}"] = rotate(img, ang)
    for k in [3,7,11]:
        distorted[f"{name}_blur{k}"] = blur(img, k)
    for s in [5,10,20]:
        distorted[f"{name}_noise{s}"] = noise(img, s)

for k,img in {**images,**distorted}.items():
    cv2.imwrite(f"{OUT_DIR}/{k}.png", img)

# -----------------------------
# Metrics
# -----------------------------
def mse(a,b): return np.mean((a-b)**2)
def ncc(a,b): return pearsonr(a.flatten(),b.flatten())[0]
def mutual_info(a,b): return mutual_info_score(a.flatten(),b.flatten())
def grad_corr(a,b):
    return pearsonr(sobel(a).flatten(), sobel(b).flatten())[0]
def edge_overlap(a,b):
    ea = sobel(a)>0.05
    eb = sobel(b)>0.05
    return np.sum(ea & eb)/np.sum(ea | eb)

# -----------------------------
# Build pairs
# -----------------------------
pairs=[]

for base in images:
    for dname,dimg in distorted.items():
        if dname.startswith(base):
            pairs.append((base,dname,images[base],dimg,"same"))

pairs += [
    ("R","G",images["R"],images["G"],"different"),
    ("R","B",images["R"],images["B"],"different"),
    ("G","B",images["G"],images["B"],"different"),
    ("gray","R",images["gray"],images["R"],"different"),
]

# -----------------------------
# Compute metrics
# -----------------------------
print("Calculando métricas...")

rows=[]
for idx,(n1,n2,i1,i2,label) in enumerate(pairs):
    print(f"{idx+1}/{len(pairs)}  {n1} vs {n2}")

    rows.append({
        "pair":idx,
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
df.to_csv("metric_results_ALL.csv",index=False)

# -----------------------------
# LINE PLOTS
# -----------------------------
print("Gerando gráficos de linhas...")

metrics = ["MSE","SSIM","NCC","MI","GradCorr","EdgeOverlap"]

for m in metrics:

    plt.figure()

    same_vals = df[df["class"]=="same"][m].reset_index(drop=True)
    diff_vals = df[df["class"]=="different"][m].reset_index(drop=True)

    plt.plot(same_vals.values, label="same")
    plt.plot(diff_vals.values, label="different")

    plt.title(f"{m} — Line Comparison")
    plt.xlabel("Experimento")
    plt.ylabel(m)
    plt.legend()

    plt.savefig(f"{m}_lineplot.png")
    plt.close()

# -----------------------------
# Mean curves (running mean)
# -----------------------------
for m in metrics:

    plt.figure()

    same_vals = df[df["class"]=="same"][m].expanding().mean()
    diff_vals = df[df["class"]=="different"][m].expanding().mean()

    plt.plot(same_vals.values, label="same mean")
    plt.plot(diff_vals.values, label="different mean")

    plt.title(f"{m} — Running Mean")
    plt.xlabel("Experimento")
    plt.ylabel("Mean")
    plt.legend()

    plt.savefig(f"{m}_running_mean.png")
    plt.close()

# -----------------------------
# Michelson discrimination line plot
# -----------------------------
summary=[]

for m in metrics:
    same = df[df["class"]=="same"][m].mean()
    diff = df[df["class"]=="different"][m].mean()
    D = abs(same-diff)/(same+diff)
    summary.append(D)

plt.figure()
plt.plot(metrics, summary, marker="o")
plt.title("Michelson Discrimination — Line Plot")
plt.ylabel("Discrimination")
plt.savefig("michelson_line.png")
plt.close()

print("FINALIZADO — gráficos de linhas gerados.")
