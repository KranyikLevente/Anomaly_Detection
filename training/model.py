import tensorflow as tf
from keras.layers import Input, Conv2D, MaxPooling2D, UpSampling2D, Multiply
from keras.models import Model

def attention_module(x):
    # Optional attention mechanism (Spatial Attention)
    # Allows the model to focus on relevant pixels, dampening background noise
    attention_map = Conv2D(1, (1, 1), activation='sigmoid', padding='same')(x)
    return Multiply()([x, attention_map])

def create_autoencoder(input_shape):
    """
    Constructs a Convolutional Autoencoder.
    Structure: Encoder (Compression) -> Bottleneck -> Decoder (Reconstruction)
    """
    input_img = Input(shape=input_shape) # Expecting (256, 256, 3)

    # --- ENCODER (Feature Extraction) ---
    
    # Block 1: 256x256 -> 128x128
    x = Conv2D(32, 3, activation='relu', padding='same')(input_img)
    x = MaxPooling2D(2, padding='same')(x)

    # Block 2: 128x128 -> 64x64
    x = Conv2D(64, 3, activation='relu', padding='same')(x)
    x = MaxPooling2D(2, padding='same')(x)

    # Block 3: 64x64 -> 32x32
    x = Conv2D(128, 3, activation='relu', padding='same')(x)
    x = MaxPooling2D(2, padding='same')(x)
    
    # Note: Deeper layers (16x16) commented out to reduce model complexity 
    # and prevent overfitting on smaller datasets.
    """
    x = Conv2D(256, 3, activation='relu', padding='same')(x)
    x = MaxPooling2D(2, padding='same')(x)
    """

    # --- BOTTLENECK (Latent Space) ---
    # This is the most compressed representation of the image features.
    encoded = Conv2D(256, 1, activation='relu', padding='same')(x)

    # --- DECODER (Reconstruction) ---
    # Mirroring the encoder structure to upscale back to original resolution.

    """
    # 16x16 -> 32x32 restore (disabled matching encoder)
    x = Conv2D(256, 3, activation='relu', padding='same')(encoded)
    x = UpSampling2D(2)(x)
    """

    # 32x32 -> 64x64
    x = Conv2D(128, 3, activation='relu', padding='same')(encoded)
    x = UpSampling2D(2)(x)

    # 64x64 -> 128x128
    x = Conv2D(64, 3, activation='relu', padding='same')(x)
    x = UpSampling2D(2)(x)

    # 128x128 -> 256x256
    x = Conv2D(32, 3, activation='relu', padding='same')(x)
    x = UpSampling2D(2)(x)

    # --- OUTPUT LAYER ---
    # Sigmoid activation is crucial here because inputs were normalized to [0, 1].
    # It ensures the output pixel values are also in the [0, 1] range.
    decoded = Conv2D(input_shape[2], 3, activation='sigmoid', padding='same')(x)

    # Model Compilation
    autoencoder = Model(input_img, decoded)
    
    # Using MeanAbsoluteError (MAE) instead of MSE because it tends to produce
    # less blurry edges in image reconstruction tasks.
    autoencoder.compile(
        optimizer='adam',
        loss=tf.keras.losses.MeanAbsoluteError()
    )

    return autoencoder