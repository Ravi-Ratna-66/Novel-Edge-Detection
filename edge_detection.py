import cv2
import numpy as np
import pywt
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from sklearn.metrics import precision_recall_fscore_support

# ----------------------------------------------
# 1. Basic Operators
# ----------------------------------------------


def sobel_edge(img):
    sx = cv2.Sobel(img, cv2.CV_32F, 1, 0)
    sy = cv2.Sobel(img, cv2.CV_32F, 0, 1)
    return cv2.magnitude(sx, sy)

def prewitt_edge(img):
    kernelx = np.array([[1, 0, -1],
                        [1, 0, -1],
                        [1, 0, -1]], dtype=np.float32)
    kernely = np.array([[1, 1, 1],
                        [0, 0, 0],
                        [-1, -1, -1]], dtype=np.float32)
    px = cv2.filter2D(img, -1, kernelx)
    py = cv2.filter2D(img, -1, kernely)
    return cv2.magnitude(px, py)

def laplacian_edge(img):
    return cv2.Laplacian(img, cv2.CV_32F, ksize=3)

def wavelet_edge(img):
    coeffs2 = pywt.dwt2(img, 'haar')
    _, (LH, HL, HH) = coeffs2
    mag = np.sqrt(LH**2 + HL**2 + HH**2)
    return cv2.resize(mag, (img.shape[1], img.shape[0]))

# ----------------------------------------------
# 2. Adaptive Hybrid Fusion (α-map + β sharpen)
# ----------------------------------------------

def adaptive_hybrid(img_gray, beta=0.25, eps=1e-6):

    # --- Gradient magnitude for α-map ---
    gx = cv2.Sobel(img_gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(img_gray, cv2.CV_32F, 0, 1)
    G = np.sqrt(gx*gx + gy*gy)
    G_norm = G / (G.max() + eps)
    alpha = G_norm  # α-map

    # --- Component edges ---
    E_sobel = sobel_edge(img_gray)
    E_prewitt = prewitt_edge(img_gray)
    E_lap = laplacian_edge(img_gray)
    E_wave = wavelet_edge(img_gray)

    # (Optional) combine Sobel+Prewitt → Canny-like gradient
    E_grad = (E_sobel + E_prewitt) * 0.5

    # --- Fusion ---
    fused = alpha * E_wave + (1 - alpha) * E_grad + beta * E_lap
    fused = np.clip(fused, 0, None)
    fused = fused / (fused.max() + eps)

    return fused, alpha

# ----------------------------------------------
# 3. Reconstructed Image for PSNR/SSIM
# ----------------------------------------------

def reconstruct_image(img_gray, edges):
    base = cv2.GaussianBlur(img_gray, (7,7), 1.0)
    recon = np.clip(base + edges, 0, 1)
    return recon

# ----------------------------------------------
# 4. Evaluation Metrics
# ----------------------------------------------

def compute_metrics(original, recon, edge_map, gt=None):
    out = {}

    out["PSNR"] = psnr(original, recon, data_range=1.0)
    out["SSIM"] = ssim(original, recon, data_range=1.0)

    if gt is not None:
        pred_bin = (edge_map > 0.2).astype(np.uint8)
        gt_bin = gt.astype(np.uint8)

        p, r, f1, _ = precision_recall_fscore_support(
            gt_bin.ravel(), pred_bin.ravel(), average='binary'
        )
        out["Precision"] = p
        out["Recall"] = r
        out["F1"] = f1

    return out

# ----------------------------------------------
# 5. MAIN PIPELINE
# ----------------------------------------------

def run_hybrid_pipeline(image_path, gt_path=None):

    # Load
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) / 255.0
    img_gray = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY) / 255.0

    # Hybrid Model
    edges, alpha_map = adaptive_hybrid(img_gray, beta=0.25)

    # Reconstructed for PSNR/SSIM
    recon = reconstruct_image(img_gray, edges)

    # Ground truth loading
    gt = None
    if gt_path:
        gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
        gt = (gt / 255.0)
        gt = (gt > 0.5).astype(np.uint8)

    # Metrics
    results = compute_metrics(img_gray, recon, edges, gt)

    return edges, alpha_map, recon, results

# ----------------------------------------------
# 6. EXAMPLE USAGE
# ----------------------------------------------

# edges, alpha, recon, results = run_hybrid_pipeline("my_image.jpg", "ground_truth.png")
# print(results)
# ==========================================
# ✅ Adaptive Hybrid Edge Detector (Final Optimized Version)
# ==========================================

!pip install scikit-image pywavelets numpy pandas matplotlib --quiet

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from skimage import data, color, util, filters, metrics, transform
import pywt
from skimage import io, color, util
from skimage.util import img_as_float

# --- Load Image ---


image_path = "test2.jpg"
img_color = io.imread(image_path)
img = img_as_float(io.imread(image_path, as_gray=True))               # normalize to [0,1]


# --- Noise Types ---
noises = {
    "Original": img,
    "Poisson": util.random_noise(img, mode='poisson'),
    "Salt & Pepper": util.random_noise(img, mode='s&p', amount=0.05),
    "Uniform": np.clip(img + np.random.uniform(-0.05, 0.05, img.shape), 0, 1)
}

# --- Normalize Utility ---
def normalize(img):
    img = np.nan_to_num(img)
    img = img - np.min(img)
    if np.max(img) != 0:
        img = img / np.max(img)
    return img

# --- Edge Detection Methods ---
def sobel_edge(img):
    return normalize(filters.sobel(img))

def prewitt_edge(img):
    return normalize(filters.prewitt(img))

def laplacian_edge(img):
    lap = filters.laplace(img)
    lap = np.abs(lap)
    return normalize(lap)


def wavelet_edge(img):
    coeffs2 = pywt.dwt2(img, 'haar')
    LL, (LH, HL, HH) = coeffs2
    edge = np.sqrt(LH**2 + HL**2 + HH**2)
    edge_resized = transform.resize(edge, img.shape, anti_aliasing=True)
    return normalize(edge_resized)

# --- True Adaptive Hybrid Edge Detector ---
def adaptive_hybrid_edge(img, beta=0.05):
    sob = filters.sobel(img)
    pre = filters.prewitt(img)
    lap = filters.laplace(img)

    # Normalize individual edges
    sob = normalize(sob)
    pre = normalize(pre)
    lap = normalize(lap)

    # Adaptive alpha map based on gradient strength
    grad_strength = np.sqrt(sob**2 + pre**2)
    alpha_map = np.clip(1 - grad_strength, 0.2, 0.8)  # pixel-wise adaptive blending

    # Combine Sobel & Prewitt adaptively
    hybrid = alpha_map * pre + (1 - alpha_map) * sob

    # Optional Laplacian sharpening
    hybrid = np.clip(hybrid + beta * lap, 0, 1)
    return normalize(hybrid)

# --- Metrics Function ---
def compute_metrics(original, edge):
    psnr = metrics.peak_signal_noise_ratio(original, edge, data_range=1)
    ssim = metrics.structural_similarity(original, edge, data_range=1)
    mse = metrics.mean_squared_error(original, edge)
    return psnr, ssim, mse

# --- Optimize β for Adaptive Hybrid ---
best_psnr, best_ssim, best_mse = 0, 0, 1e9
best_beta = 0

for beta in np.arange(0, 0.31, 0.05):
    psnr_total, ssim_total, mse_total = 0, 0, 0
    for noise_img in noises.values():
        edge = adaptive_hybrid_edge(noise_img, beta)
        psnr, ssim, mse = compute_metrics(noise_img, edge)
        psnr_total += psnr
        ssim_total += ssim
        mse_total += mse
    avg_psnr = psnr_total / len(noises)
    avg_ssim = ssim_total / len(noises)
    avg_mse = mse_total / len(noises)
    if avg_ssim > best_ssim:  # prioritize SSIM
        best_psnr, best_ssim, best_mse = avg_psnr, avg_ssim, avg_mse
        best_beta = beta

print("=== Optimized Adaptive Hybrid Parameters ===")
print(f"Best β: {best_beta:.2f}")
print(f"Avg PSNR: {best_psnr:.4f} dB, SSIM: {best_ssim:.4f}, MSE: {best_mse:.6f}")
print("============================================\n")

# --- Compare Methods ---
methods = {
    "Sobel": sobel_edge,
    "Prewitt": prewitt_edge,
    "Laplacian": laplacian_edge,
    "Wavelet": wavelet_edge,
    "Adaptive Hybrid": lambda x: adaptive_hybrid_edge(x, best_beta)
}

results = []

for name, func in methods.items():
    for nname, nimg in noises.items():
        edge = func(nimg)
        psnr, ssim, mse = compute_metrics(nimg, edge)
        results.append([name, nname, psnr, ssim, mse])

df = pd.DataFrame(results, columns=["Method", "Noise Type", "PSNR", "SSIM", "MSE"])
pivot = df.pivot(index="Method", columns="Noise Type", values=["PSNR", "SSIM", "MSE"])
print("=== Edge Detection Metrics across Noise Types ===\n")
print(pivot)

# --- Performance Improvement of Adaptive Hybrid ---
print("\n=== Performance Improvement of Adaptive Hybrid over Others ===\n")
base = pivot.loc["Adaptive Hybrid"]
for noise in noises.keys():
    for other in ["Sobel", "Prewitt", "Laplacian", "Wavelet"]:
        psnr_gain = (base[("PSNR", noise)] - pivot.loc[other, ("PSNR", noise)]) / pivot.loc[other, ("PSNR", noise)] * 100
        ssim_gain = (base[("SSIM", noise)] - pivot.loc[other, ("SSIM", noise)]) / pivot.loc[other, ("SSIM", noise)] * 100
        mse_gain = (base[("MSE", noise)] - pivot.loc[other, ("MSE", noise)]) / pivot.loc[other, ("MSE", noise)] * 100
        print(f"{noise:<12} | {other:<10} →  PSNR:{psnr_gain:+.2f}% | SSIM:{ssim_gain:+.2f}% | MSE:{mse_gain:+.2f}%")
    print("-" * 85)

# --- Visualization ---
fig, ax = plt.subplots(1, 5, figsize=(18, 5))
ax[0].imshow(img_color); ax[0].set_title("Original (Color)")
ax[1].imshow(sobel_edge(img), cmap='gray'); ax[1].set_title("Sobel")
ax[2].imshow(prewitt_edge(img), cmap='gray'); ax[2].set_title("Prewitt")
ax[3].imshow(laplacian_edge(img), cmap='gray'); ax[3].set_title("Laplacian")
ax[4].imshow(adaptive_hybrid_edge(img, best_beta), cmap='gray'); ax[4].set_title("Proposed Model")
for a in ax: a.axis("off")
plt.show()
