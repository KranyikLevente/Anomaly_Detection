import os
import cv2
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

# --- CONFIGURATION ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = "autoencoder_model.keras"
MEAN_ERROR_PATH = "mean_error_map.npy"

# Assumes standard Dataset structure
TEST_DATA_DIR = os.path.join(BASE_DIR, '..', "data", "bottle", "test")

CATEGORIES = ["good", "broken_large", "broken_small", "contamination"]
IMAGES_PER_CATEGORY = 5

# Calibration Parameter: Noise floor to filter out background variations
THRESHOLD_NOISE_GATE = 0.1 

# --- HELPER FUNCTIONS ---

def load_image(path):
    """
    Loads and pre-processes an image for inference.
    Returns: Normalized tensor (256, 256, 3) in [0, 1] range.
    """
    img = cv2.imread(path)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (256, 256))
    return img.astype("float32") / 255.0

def anomaly_map(original, reconstructed):
    """
    Computes pixel-wise Mean Absolute Error (MAE).
    """
    return np.mean(np.abs(original - reconstructed), axis=-1)

def get_filtered_heatmap(heatmap, mean_error_map):
    """
    Applies the full post-processing pipeline to calculate the final anomaly score.
    Pipeline:
      1. Static Error Suppression (using learned mean_error_map)
      2. Center Boosting (Geometric weighting)
      3. Noise Gating (Thresholding)
    """

    # --- 1. Static Feature Suppression ---
    # Reduces false positives from recurring textures
    mean_err = mean_error_map.mean(axis=-1) if mean_error_map.ndim == 3 else mean_error_map.copy()

    # Local smoothing to account for minor misalignments
    mean_err_blurred = cv2.GaussianBlur(mean_err, (5, 5), 0)

    # Normalize error map to [0, 1]
    mean_err_norm = (mean_err_blurred - mean_err_blurred.min()) / \
                    (mean_err_blurred.max() - mean_err_blurred.min() + 1e-8)

    # Inverse weighting: High error areas in training get lower weights here
    suppression_strength = 10.0
    learned_weights = 1.0 / (1.0 + suppression_strength * mean_err_norm)
    learned_weights = np.clip(learned_weights, 0.1, 1.0)

    weighted_heatmap = heatmap * learned_weights

    # --- 2. Geometric Weighting (Region of Interest) ---
    # Increases sensitivity in the center of the image
    h, w = heatmap.shape
    cy, cx = h // 2, w // 2
    Y, X = np.ogrid[:h, :w]
    dist_map = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)

    geo_weights = np.ones_like(heatmap, dtype=np.float32)
    geo_weights[dist_map < 70] = 2.0
    geo_weights[dist_map < 50] = 2.5

    weighted_heatmap *= geo_weights

    # --- 3. Noise Gating ---
    # Removes low-intensity noise below the defined threshold
    filtered_map = weighted_heatmap.copy()
    filtered_map[filtered_map < THRESHOLD_NOISE_GATE] = 0.0

    # Calculate global score (mean intensity of the filtered map)
    score = float(np.mean(filtered_map))

    return filtered_map, score

# --- EXECUTION ---

def run_test():
    """
    Iterates through test categories to validate model performance and
    calibrate thresholds.
    """
    if not os.path.exists(MODEL_PATH) or not os.path.exists(MEAN_ERROR_PATH):
        print("[ERROR] Model or Mean Error Map not found. Run training first.")
        return

    # Load artifacts
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    mean_error_map = np.load(MEAN_ERROR_PATH)

    print(f"[INFO] Active Noise Gate Threshold: {THRESHOLD_NOISE_GATE}")
    print("-" * 60)

    # Process each test category
    for category in CATEGORIES:
        folder_path = os.path.join(TEST_DATA_DIR, category)
        if not os.path.exists(folder_path):
            continue

        print(f"\n[CATEGORY] {category.upper()}")
        files = sorted(f for f in os.listdir(folder_path) if f.endswith(('.png', '.jpg')))
        scores = []

        for i, filename in enumerate(files[:IMAGES_PER_CATEGORY]):
            img = load_image(os.path.join(folder_path, filename))

            # Inference
            recon = model.predict(img[None, ...], verbose=0)[0]

            # Post-processing
            hm = anomaly_map(img, recon)
            filtered_hm, score = get_filtered_heatmap(hm, mean_error_map)
            scores.append(score)

            print(f"  {filename:<15} -> Score: {score:.5f}")

            # Visualization (Save first image of each category for inspection)
            if i == 0:
                plt.figure(figsize=(12, 4))
                plt.subplot(1, 3, 1); plt.imshow(img); plt.title("Input"); plt.axis("off")
                plt.subplot(1, 3, 2); plt.imshow(recon); plt.title("Reconstruction"); plt.axis("off")
                plt.subplot(1, 3, 3)
                plt.imshow(filtered_hm, cmap="jet", vmin=0, vmax=0.5)
                plt.title(f"Filtered Error\nScore: {score:.5f}")
                plt.colorbar(); plt.axis("off")
                
                output_file = f"calibration_result_{category}.png"
                plt.savefig(output_file)
                plt.close()

        if scores:
            print(f"  [SUMMARY] Average Score: {np.mean(scores):.5f}")

if __name__ == "__main__":
    run_test()