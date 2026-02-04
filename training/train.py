from model import create_autoencoder
from loss import calculate_score, anomaly_map 
import os
import numpy as np
import mlflow
import mlflow.keras
import matplotlib.pyplot as plt
import cv2

# --- CONFIGURATION ---
BATCH_SIZE = 16
EPOCHS = 30
VALIDATION_SPLIT = 0.1

print("Loading preprocessed data...")

# Load the dataset prepared by the preprocessing script
X_train = np.load('bottle_data.npy', allow_pickle=True)
print(f"Training data shape: {X_train.shape}")

input_shape = X_train.shape[1:] 
print(f"Input shape: {input_shape}")

# -------------------
# MODEL INITIALIZATION
# -------------------
model = create_autoencoder(input_shape)
model.summary()

# Set up experiment tracking
mlflow.set_experiment("Autoencoder_Bottle_Anomaly_Detection")

with mlflow.start_run():
    # Log hyperparameters for reproducibility
    mlflow.log_param("input_shape", input_shape)
    mlflow.log_param("epochs", EPOCHS)
    mlflow.log_param("batch_size", BATCH_SIZE)
    mlflow.log_param("architecture", "Conv-Autoencoder (3-layer depth)")

    # --- TRAINING PHASE ---
    # The Autoencoder learns to reconstruct normal images
    history = model.fit(
        X_train,
        X_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=VALIDATION_SPLIT,
        verbose=1
    )

    # Log final metrics
    mlflow.log_metric("loss", history.history['loss'][-1])
    mlflow.log_metric("val_loss", history.history['val_loss'][-1])

    # Save the trained model
    model.save("autoencoder_model.keras")
    mlflow.keras.log_model(model, "model")

    # ==========================================
    # 1. STATIC ERROR MAP GENERATION
    # ==========================================
    print("Computing static error map (Learning normal reconstruction error)...")

    # Predict on the training set to identify systematic errors (e.g., complex textures)
    # This map will be used to suppress false positives in production.
    X_hat = model.predict(X_train, batch_size=8)
    error_maps = np.abs(X_train - X_hat)
    mean_error_map = np.mean(error_maps, axis=0)

    # Save artifacts for the inference service
    np.save("mean_error_map.npy", mean_error_map)
    mlflow.log_artifact("mean_error_map.npy")
    
    # Visualization: Heatmap of the static error
    plt.figure(figsize=(5, 5))
    if len(mean_error_map.shape) == 3:
        plt.imshow(mean_error_map.mean(axis=-1), cmap="jet")
    else:
        plt.imshow(mean_error_map, cmap="jet")
    plt.title("Static Error Map (Typical Noise Profile)")
    plt.colorbar()
    plt.savefig("mean_error_map_viz.png")
    plt.close()
    mlflow.log_artifact("mean_error_map_viz.png")

    print("Static error map saved.")

    # ==========================================
    # 2. BASELINE SCORE CALCULATION
    # ==========================================
    # Calculate anomaly scores on "Good" images to establish a baseline threshold.
    
    X_predicted = model.predict(X_train[:50])
    Structure_Scores = []
    
    print("\n--- Training Data Evaluation (Calculating Baseline) ---")
    for i in range(50):
        input_img = X_train[i]
        reconstructed = X_predicted[i]
        
        # Compute raw difference map
        hm = anomaly_map(input_img, reconstructed)
        
        # Compute final weighted score
        s_score = calculate_score(hm, mean_error_map)
        
        Structure_Scores.append(s_score)
        
        if i % 10 == 0:
            print(f"Img {i}: Structure Score: {s_score:.5f}")

    # ==========================================
    # 3. TEST SET EVALUATION & VISUALIZATION
    # ==========================================
    # Evaluate performance on unseen test images (both anomalies and good samples)
    
    print("\n--- Real Test Images Evaluation ---")
    
    # Helper function to process and visualize test images
    def evaluate_and_plot(file_path, index, label_prefix):
        if not os.path.exists(file_path):
            return

        # Preprocess
        img = cv2.imread(file_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (256, 256))
        input_img = img.astype("float32") / 255.0

        # Inference
        reconstructed = model.predict(input_img[None], verbose=0)[0]
        
        # Scoring
        hm = anomaly_map(input_img, reconstructed)
        s_score = calculate_score(hm, mean_error_map)

        # Visualization Dashboard
        plt.figure(figsize=(12, 4)) 
        
        # 1. Original Input
        plt.subplot(1, 3, 1)
        plt.imshow(input_img)
        plt.title(f"{label_prefix}. Input")
        plt.axis('off')

        # 2. Reconstruction
        plt.subplot(1, 3, 2)
        plt.imshow(reconstructed)
        plt.title(f"{label_prefix}. Reconstruction")
        plt.axis('off')

        # 3. Weighted Error Map
        plt.subplot(1, 3, 3)
        
        # Re-apply weighting logic for visualization purposes
        if len(mean_error_map.shape) == 3:
            mean_err = mean_error_map.mean(axis=-1)
        else:
            mean_err = mean_error_map
        mean_err_norm = (mean_err - mean_err.min()) / (mean_err.max() - mean_err.min() + 1e-8)
        weights = 1.0 - 0.7 * mean_err_norm
        weights = np.clip(weights, 0.3, 1.0)
        
        visual_heatmap = hm * weights 

        plt.imshow(visual_heatmap, cmap='jet', vmin=0, vmax=np.max(visual_heatmap)*1.2) 
        plt.title(f"{label_prefix}. Weighted Error\nScore: {s_score:.5f}")
        plt.axis('off')
        plt.colorbar(fraction=0.046, pad=0.04)
        
        plt.tight_layout()
        filename = f"dashboard_{index}.png"
        plt.savefig(filename)
        plt.close()

        mlflow.log_artifact(filename)
        print(f"Processed {file_path} -> Score: {s_score:.5f}")

    # Process Contamination samples (Anomalies)
    for i in range(5):
        evaluate_and_plot(f"data/bottle/test/contamination/0{i+14}.png", i+1, "Anomaly")

    # Process Good samples (Normal)
    for i in range(3):
        evaluate_and_plot(f"data/bottle/test/good/0{i+10}.png", i+10, "Normal")

    print("Training and Evaluation finished.")

    # Print baseline statistics
    print('Structure Scores (Train samples):', Structure_Scores[:10])
    print(f"Max Good Structure Score: {np.max(Structure_Scores):.5f}")