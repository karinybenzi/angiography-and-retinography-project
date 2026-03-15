import cv2
import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity as ssim
from skimage.filters import sobel
from scipy.stats import pearsonr
from sklearn.metrics import mutual_info_score
import os

# -----------------------------
# CONFIG
# -----------------------------
IMG_PATH = r"C:\Users\Kariny\Downloads\MARIA ELENA JORGE DA SILVA_4_RET_COLORIDA_2 (1).BMP"
OUT_DIR = "output_images"
os.makedirs(OUT_DIR, exist_ok=True)

# -----------------------------
# Load image
# -----------------------------
rgb = cv2.imread(IMG_PATH)
rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)

# -----------------------------
# Create mono images
# -----------------------------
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

# Save base images
for k,img in images.items():
    cv2.imwrite(f"{OUT_DIR}/{k}.png", img)

# -----------------------------
# Distortions
# -----------------------------
def rotate(img, angle):
    h,w = img.shape
    M = cv2.getRotationMatrix2D((w//2,h//2), angle, 1)
    return cv2.warpAffine(img, M, (w,h))

def blur(img):
    return cv2.GaussianBlur(img,(9,9),0)

def noise(img):
    n = np.random.normal(0,10,img.shape)
    return np.clip(img+n,0,255).astype(np.uint8)

# -----------------------------
# Create distorted versions
# -----------------------------
distorted = {}
for k,img in images.items():
    distorted[f"{k}_rot15"] = rotate(img,15)
    distorted[f"{k}_blur"] = blur(img)
    distorted[f"{k}_noise"] = noise(img)

# Save distorted
for k,img in distorted.items():
    cv2.imwrite(f"{OUT_DIR}/{k}.png", img)

# -----------------------------
# Metrics
# -----------------------------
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

# -----------------------------
# Generate pairs
# -----------------------------
pairs = []

# same structure
pairs.append(("gray","G",images["gray"],images["G"],"same"))
pairs.append(("gray","G_rot15",images["gray"],distorted["G_rot15"],"same"))
pairs.append(("gray","G_blur",images["gray"],distorted["G_blur"],"same"))
pairs.append(("gray","G_noise",images["gray"],distorted["G_noise"],"same"))

pairs.append(("R","R_rot15",images["R"],distorted["R_rot15"],"same"))
pairs.append(("B","B_blur",images["B"],distorted["B_blur"],"same"))

# different structure
pairs.append(("R","G",images["R"],images["G"],"different"))
pairs.append(("B","gray",images["B"],images["gray"],"different"))
pairs.append(("R","B",images["R"],images["B"],"different"))

# -----------------------------
# Compute metrics
# -----------------------------
rows=[]
for name1,name2,i1,i2,label in pairs:
    rows.append({
        "img1":name1,
        "img2":name2,
        "class":label,
        "MSE":mse(i1,i2),
        "SSIM":ssim(i1,i2),
        "NCC":ncc(i1,i2),
        "MI":mutual_info(i1,i2),
        "GradCorr":grad_corr(i1,i2),
        "EdgeOverlap":edge_overlap(i1,i2)
    })

df = pd.DataFrame(rows)
df.to_csv("metric_results.csv",index=False)

# -----------------------------
# Michelson discrimination
# -----------------------------
metrics = ["MSE","SSIM","NCC","MI","GradCorr","EdgeOverlap"]
summary=[]

for m in metrics:
    same = df[df["class"]=="same"][m].mean()
    diff = df[df["class"]=="different"][m].mean()
    D = abs(same-diff)/(same+diff)
    summary.append([m,same,diff,D])

summary_df = pd.DataFrame(summary,columns=["Metric","Mean_Same","Mean_Diff","Michelson"])
summary_df.to_csv("metric_discrimination.csv",index=False)

print(summary_df.sort_values("Michelson",ascending=False))
