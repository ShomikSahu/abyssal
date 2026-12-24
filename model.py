"""Convolutional Autoencoder definition for the ABYSSAL prototype.

Learns to compress and reconstruct 128x128x3 unlabelled bathymetric image
patches without requiring geological labels.
"""

import tensorflow as tf


def build_autoencoder_model(input_shape=(128, 128, 3)) -> tf.keras.Model:
    """Create and compile a minimal symmetric Convolutional Autoencoder.

    Encoder:
    - Input (128x128x3)
    - Conv2D(16, 3x3, ReLU) -> MaxPooling2D(2x2)  [64x64x16]
    - Conv2D(32, 3x3, ReLU) -> MaxPooling2D(2x2)  [32x32x32]
    - Conv2D(64, 3x3, ReLU) -> MaxPooling2D(2x2)  [16x16x64]

    Decoder:
    - Conv2D(64, 3x3, ReLU) -> UpSampling2D(2x2)  [32x32x64]
    - Conv2D(32, 3x3, ReLU) -> UpSampling2D(2x2)  [64x64x32]
    - Conv2D(16, 3x3, ReLU) -> UpSampling2D(2x2)  [128x128x16]
    - Conv2D(3, 3x3, Sigmoid)                     [128x128x3]
    """
    inputs = tf.keras.layers.Input(shape=input_shape, name="input_patch")

    # Encoder
    x = tf.keras.layers.Conv2D(16, (3, 3), activation="relu", padding="same", name="enc_conv1")(inputs)
    x = tf.keras.layers.MaxPooling2D((2, 2), padding="same", name="enc_pool1")(x)
    x = tf.keras.layers.Conv2D(32, (3, 3), activation="relu", padding="same", name="enc_conv2")(x)
    x = tf.keras.layers.MaxPooling2D((2, 2), padding="same", name="enc_pool2")(x)
    x = tf.keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same", name="enc_conv3")(x)
    encoded = tf.keras.layers.MaxPooling2D((2, 2), padding="same", name="enc_pool3")(x)

    # Decoder
    x = tf.keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same", name="dec_conv1")(encoded)
    x = tf.keras.layers.UpSampling2D((2, 2), name="dec_up1")(x)
    x = tf.keras.layers.Conv2D(32, (3, 3), activation="relu", padding="same", name="dec_conv2")(x)
    x = tf.keras.layers.UpSampling2D((2, 2), name="dec_up2")(x)
    x = tf.keras.layers.Conv2D(16, (3, 3), activation="relu", padding="same", name="dec_conv3")(x)
    x = tf.keras.layers.UpSampling2D((2, 2), name="dec_up3")(x)
    outputs = tf.keras.layers.Conv2D(3, (3, 3), activation="sigmoid", padding="same", name="reconstructed_output")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="abyssal_autoencoder")
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model
