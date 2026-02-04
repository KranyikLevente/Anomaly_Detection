import numpy as np
import cv2

def anomaly_map(original, reconstructed):
    """
    Computes the reconstruction error map (MAE) per pixel.
    """
    # Collapse RGB channels to a single intensity channel representing error magnitude
    return np.mean(np.abs(original - reconstructed), axis=-1)

def calculate_score(heatmap, mean_error_map):
    """
    Calculates a scalar anomaly score by applying weighted filtering to the raw heatmap.
    Focuses on central objects while suppressing static background noise.
    """
    
    # --- 1. Static Feature Suppression ---
    # Goal: Reduce false positives caused by textures that are always hard to reconstruct (e.g., bottle threads).
    
    # Handle dimensions for the static error map
    mean_err = mean_error_map.mean(axis=-1) if mean_error_map.ndim == 3 else mean_error_map.copy()

    # Smooth the error map to create a generalized noise profile
    mean_err_blurred = cv2.GaussianBlur(mean_err, (5, 5), 0)

    # Normalize to [0, 1] range for weighting calculations
    # Added epsilon (1e-8) for numerical stability
    mean_err_norm = (mean_err_blurred - mean_err_blurred.min()) / \
                    (mean_err_blurred.max() - mean_err_blurred.min() + 1e-8)

    # Inverse weighting: High static error areas get lower weights
    suppression_strength = 10.0
    learned_weights = 1.0 / (1.0 + suppression_strength * mean_err_norm)
    learned_weights = np.clip(learned_weights, 0.1, 1.0)

    # Apply suppression to the current heatmap
    weighted_heatmap = heatmap * learned_weights

    # --- 2. Region of Interest (ROI) Boosting ---
    # Goal: Increase sensitivity in the center where the main object is located.

    h, w = weighted_heatmap.shape
    cy, cx = h // 2, w // 2
    
    # Create a distance map from the center
    Y, X = np.ogrid[:h, :w]
    dist_map = np.sqrt((X - cx)**2 + (Y - cy)**2)

    # Apply heuristic weights based on distance (Center > Edges)
    geo_weights = np.ones_like(weighted_heatmap, dtype=np.float32)
    geo_weights[dist_map < 70] = 2.0
    geo_weights[dist_map < 50] = 2.5

    weighted_heatmap *= geo_weights

    # --- 3. Noise Gating ---
    # Filter out low-intensity residuals to clean up the final score
    final_map = weighted_heatmap.copy()
    final_map[final_map < 0.1] = 0.0

    # Return the global mean as the single anomaly score
    return float(np.mean(final_map))