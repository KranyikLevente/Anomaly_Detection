import os
import sys
import numpy as np
import cv2
import tensorflow as tf
from sklearn.metrics import confusion_matrix

# Add parent directory to path to allow importing the training module
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

# Import custom loss functions
from training.loss import anomaly_map, calculate_score

# --- CONFIGURATION ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Paths to artifacts
MODEL_PATH = os.path.join(BASE_DIR, '..', 'autoencoder_model.keras')
MEAN_ERROR_PATH = os.path.join(BASE_DIR, '..', 'mean_error_map.npy')

# Test data directory
BASE_DATA_DIR = os.path.join(BASE_DIR, '..', 'data', 'bottle', 'test')

# Label mapping: 0 = Good (Negative), 1 = Defect (Positive)
TARGET_FOLDERS = {
    "good": 0,
    "broken_large": 1,
    "broken_small": 1,
    "contamination": 1
}

# Decision Threshold (Calibrated manually)
# Scores above this value are classified as Anomalies.
THRESHOLD = 0.00005


def load_image(path):
    """
    Loads, resizes (256x256), and normalizes (0-1) an image.
    """
    img = cv2.imread(path)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (256, 256))
    img = img.astype('float32') / 255.0
    return img


def evaluate_system():
    # 1. INITIALIZATION
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Model not found at: {MODEL_PATH}")
        return
    
    if not os.path.exists(MEAN_ERROR_PATH):
        print(f"[ERROR] Mean Error Map not found at: {MEAN_ERROR_PATH}")
        return

    print("[INFO] Loading resources...")
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    mean_error_map = np.load(MEAN_ERROR_PATH)
    print("[INFO] Model and Error Map loaded successfully.")
    
    print("-" * 60)
    print(f"[CONFIG] Decision Threshold: {THRESHOLD}")
    print("-" * 60)

    results = [] 

    # 2. BATCH PROCESSING
    print("[INFO] Starting evaluation loop...")
    
    for folder_name, label in TARGET_FOLDERS.items():
        folder_path = os.path.join(BASE_DATA_DIR, folder_name)
        if not os.path.exists(folder_path):
            print(f"[WARNING] Folder not found: {folder_name}")
            continue
        
        files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.png', '.jpg'))]
        # Only log folder processing if verbose is needed, otherwise keep it clean
        # print(f"[INFO] Processing: {folder_name} ({len(files)} images)")

        for file in files:
            img_path = os.path.join(folder_path, file)
            img = load_image(img_path)
            if img is None: continue

            # --- INFERENCE PIPELINE ---
            
            # 1. Reconstruction
            recon = model.predict(np.expand_dims(img, axis=0), verbose=0)[0]
            
            # 2. Anomaly Map Generation
            hm = anomaly_map(img, recon)
            
            # 3. Score Calculation (Center Boost + Noise Gating)
            score = calculate_score(hm, mean_error_map)
            
            results.append((file, label, score))

    # 3. METRICS CALCULATION
    y_true, y_pred = [], []
    
    print("\n[REPORT] Detailed Failures:")
    print("-" * 60)
    
    has_errors = False
    for name, label, score in results:
        is_defect = score > THRESHOLD
        
        y_true.append(label)
        y_pred.append(int(is_defect))

        # False Negative (FN): Defect missed by the system (CRITICAL)
        if label == 1 and not is_defect:
            print(f"[FALSE NEGATIVE] File: {name:<20} | Score: {score:.6f} < Limit")
            has_errors = True
        
        # False Positive (FP): Good product marked as defect (Efficiency loss)
        if label == 0 and is_defect:
            print(f"[FALSE POSITIVE] File: {name:<20} | Score: {score:.6f} > Limit")
            has_errors = True

    if not has_errors:
        print("No classification errors found.")

    # 4. FINAL STATISTICS
    if len(y_true) > 0:
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

        accuracy = (tp + tn) / (tp + tn + fp + fn)
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0

        print("\n" + "="*60)
        print("FINAL EVALUATION SUMMARY")
        print("="*60)
        print(f"Total Samples Processed: {len(y_true)}")
        print("-" * 20)
        print(f"True Negatives (Correctly Passed):  {tn}")
        print(f"True Positives (Correctly Rejected):  {tp}")
        print(f"False Positives (False Alarm):        {fp}")
        print(f"False Negatives (Escaped Defects):    {fn}")
        print("-" * 60)
        print(f"Accuracy:  {accuracy*100:.2f}%")
        print(f"Recall:    {recall*100:.2f}%  (Sensitivity)")
        print(f"Precision: {precision*100:.2f}%")
        print("="*60)

if __name__ == "__main__":
    evaluate_system()