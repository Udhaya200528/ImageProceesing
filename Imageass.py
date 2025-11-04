import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim

# -------------------------------
# 1. IMAGE ACQUISITION
# -------------------------------

# Load image (replace with your file path)
img = cv2.imread("scene.jpg")  # ensure image exists in folder

# Resize to maintain uniform processing scale
img = cv2.resize(img, (512, 512))

# Convert to grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


# -------------------------------
# 2. NOISE MODELING
# -------------------------------

# Gaussian Noise Addition
sigma = 20
gaussian_noise = gray + np.random.normal(0, sigma, gray.shape)
gaussian_noise = np.clip(gaussian_noise, 0, 255).astype(np.uint8)

# Salt and Pepper Noise Addition
prob = 0.03
sp_noise = gray.copy()
rand = np.random.rand(*gray.shape)
sp_noise[rand < prob] = 255
sp_noise[rand > (1 - prob)] = 0


# -------------------------------
# 3. PREPROCESSING & ENHANCEMENT
# -------------------------------

# Histogram Equalization
gray_eq = cv2.equalizeHist(gray)


# -------------------------------
# 4. DENOISING FILTERS
# -------------------------------

# Gaussian Filter for Gaussian Noise
gaussian_filtered = cv2.GaussianBlur(gaussian_noise, (5, 5), 1.2)

# Median Filter for Salt-and-Pepper Noise
median_filtered = cv2.medianBlur(sp_noise, 3)


# -------------------------------
# 5. PERFORMANCE EVALUATION (PSNR & SSIM)
# -------------------------------

def compute_psnr(original, processed):
    mse = np.mean((original - processed) ** 2)
    if mse == 0:
        return float("inf")
    return 10 * np.log10((255 * 255) / mse)

psnr_gaussian = compute_psnr(gray, gaussian_filtered)
psnr_median = compute_psnr(gray, median_filtered)

ssim_gaussian = ssim(gray, gaussian_filtered)
ssim_median = ssim(gray, median_filtered)

print("\n=== DENOISING PERFORMANCE ===")
print(f"PSNR (Gaussian Filter): {psnr_gaussian:.4f}")
print(f"PSNR (Median Filter):   {psnr_median:.4f}")
print(f"SSIM (Gaussian Filter): {ssim_gaussian:.4f}")
print(f"SSIM (Median Filter):   {ssim_median:.4f}")


# -------------------------------
# 6. SEGMENTATION METHODS
# -------------------------------

# OTSU Thresholding
_, otsu_mask = cv2.threshold(gray_eq, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

# Canny Edge Detection
edges = cv2.Canny(gray_eq, 100, 200)

# K-Means Clustering (k = 3)
Z = img.reshape((-1, 3)).astype(np.float32)
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
_, labels, centers = cv2.kmeans(Z, 3, None, criteria, 10, cv2.KMEANS_PP_CENTERS)
centers = np.uint8(centers)
kmeans_output = centers[labels.flatten()].reshape(img.shape)


# -------------------------------
# 7. FEATURE EXTRACTION
# -------------------------------

# Example: Compute centroid of Otsu-segmented foreground
coords = np.column_stack(np.where(otsu_mask == 255))
centroid_x = np.mean(coords[:, 1])
centroid_y = np.mean(coords[:, 0])

print("\n=== FEATURE EXTRACTION ===")
print(f"Foreground Area (pixels): {coords.shape[0]}")
print(f"Centroid (x, y): ({centroid_x:.2f}, {centroid_y:.2f})")


# -------------------------------
# 8. SAVE RESULTS (Optional)
# -------------------------------

cv2.imwrite("1_original.jpg", img)
cv2.imwrite("2_gaussian_noise.jpg", gaussian_noise)
cv2.imwrite("3_gaussian_filtered.jpg", gaussian_filtered)
cv2.imwrite("4_sp_noise.jpg", sp_noise)
cv2.imwrite("5_median_filtered.jpg", median_filtered)
cv2.imwrite("6_otsu_mask.jpg", otsu_mask)
cv2.imwrite("7_canny_edges.jpg", edges)
cv2.imwrite("8_kmeans_output.jpg", kmeans_output)

print("\nAll processing completed successfully.")
