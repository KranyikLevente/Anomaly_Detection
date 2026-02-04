import sys
import os
import numpy as np
import cv2
import tensorflow as tf
import uvicorn
from fastapi import FastAPI, File, UploadFile, HTTPException
from prometheus_fastapi_instrumentator import Instrumentator
from prometheus_client import Counter

# Add parent directory to path to access training modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from training.loss import anomaly_map, calculate_score

# Initialize the API Application
app = FastAPI(
    title="Industrial Anomaly Detection API",
    description="Microservice for real-time visual quality inspection using Convolutional Autoencoders.",
    version="1.0.0"
)

# Global variables for caching the model in memory
# This ensures we don't reload the model for every single request (Latency Optimization)
model = None
mean_error_map = None

# Configuration Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, '..', 'autoencoder_model.keras')
MEAN_ERROR_PATH = os.path.join(BASE_DIR, '..', 'mean_error_map.npy')

# --- MONITORING METRICS ---
# Custom Prometheus metric to track business value (Good vs Bad products)
PREDICTION_COUNTER = Counter(
    "anomaly_predictions_total", 
    "Count of inspection results categorized by outcome",
    ["result"] # Label: 'normal' or 'anomaly'
)

# Setup automatic HTTP metrics (latency, error rates, etc.)
Instrumentator().instrument(app).expose(app)


@app.on_event("startup")
def load_resources():
    """
    SERVER STARTUP HOOK
    Loads the heavy AI model and static artifacts into RAM once at startup.
    This pattern is critical for high-throughput inference services.
    """
    global model, mean_error_map
    print("[INFO] Initializing Inference Service...")
    
    try:
        # Load the TensorFlow/Keras model
        if os.path.exists(MODEL_PATH):
            model = tf.keras.models.load_model(MODEL_PATH, compile=False)
            print(f"[INFO] Model loaded successfully from {MODEL_PATH}")
        else:
            print(f"[CRITICAL] Model file missing at {MODEL_PATH}")
            # In production, we might want to exit(1) here
            
        # Load the Static Error Map (for background noise suppression)
        if os.path.exists(MEAN_ERROR_PATH):
            mean_error_map = np.load(MEAN_ERROR_PATH)
            print("[INFO] Static Error Map loaded.")
        else:
            print("[WARNING] Mean error map missing. Using zero-initialization (Performance may degrade).")
            mean_error_map = np.zeros((256, 256)) 
            
    except Exception as e:
        print(f"[CRITICAL] Startup failed: {e}")
        # Propagate error but don't crash dev server immediately to allow debugging logs
        pass


@app.get("/health")
def health_check():
    """
    Kubernetes Liveness Probe endpoint.
    Used by orchestrators to check if the pod is alive.
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not initialized")
    return {"status": "healthy", "service": "anomaly-detection"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    MAIN INFERENCE ENDPOINT
    Accepts an image, runs the autoencoder model, and returns the defect probability.
    
    Process:
    1. Decode & Preprocess Image
    2. Model Inference (Reconstruction)
    3. Anomaly Scoring (Compare Input vs Reconstruction)
    4. Thresholding (Decision)
    """
    
    # 0. Safety Check
    if model is None:
        raise HTTPException(status_code=503, detail="Service unavailable: Model not loaded.")

    try:
        # 1. Image Decoding (Optimized for binary streams)
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
             raise HTTPException(status_code=400, detail="Invalid image format. Please upload a valid image.")

        # 2. Preprocessing
        # Must strictly match the training pipeline! (RGB, 256x256, Normalized)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (256, 256))
        input_tensor = img.astype('float32') / 255.0
        
        # Add batch dimension: (256, 256, 3) -> (1, 256, 256, 3)
        input_batch = np.expand_dims(input_tensor, axis=0)

        # 3. Inference 🧠
        # Running prediction in non-verbose mode for speed
        reconstructed_batch = model.predict(input_batch, verbose=0)
        reconstructed_img = reconstructed_batch[0]

        # 4. Post-Processing & Scoring
        # Calculate pixel-wise difference
        hm = anomaly_map(input_tensor, reconstructed_img)
        # Apply filters (Static suppression, Center boost, etc.)
        score = calculate_score(hm, mean_error_map)

        # 5. Business Logic (Decision)
        # Threshold calibrated via validation script (0.00005)
        THRESHOLD = 0.00005 
        is_anomaly = score > THRESHOLD
        
        # Update Prometheus Metrics
        label = "anomaly" if is_anomaly else "normal"
        PREDICTION_COUNTER.labels(result=label).inc()

        # Return structured JSON response
        return {
            "filename": file.filename,
            "anomaly_score": float(score),
            "is_anomaly": bool(is_anomaly),
            "threshold": THRESHOLD,
            "status": "NOK" if is_anomaly else "OK", # Factory standard terms (OK/NOK)
            "metadata": {
                "model_version": "v1.0",
                "service": "fastapi-inference"
            }
        }

    except Exception as e:
        print(f"[ERROR] Prediction failed: {e}")
        raise HTTPException(status_code=500, detail="Internal Server Error during processing.")

if __name__ == "__main__":
    # Start the server (Development mode)
    # In production, this file is typically run via Gunicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)