import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2


# Define the Deformable Convolution Layer (simplified version)
class DeformableConv2D(layers.Layer):
    def __init__(self, filters, kernel_size=3, strides=1, padding='same'):
        super(DeformableConv2D, self).__init__()
        self.filters = filters
        self.kernel_size = kernel_size
        self.strides = strides
        self.padding = padding
        self.conv = layers.Conv2D(filters, kernel_size, strides=strides, padding=padding)

    def call(self, inputs):
        # Placeholder for actual deformable convolution logic (using standard Conv2D for now)
        return self.conv(inputs)


# Define Deformable Multi-Self-Attention (DMSA) Module
def DMSA(inputs, num_heads=3, ff_units=512):
    attention = layers.MultiHeadAttention(num_heads=num_heads, key_dim=ff_units)(inputs, inputs)
    attention = layers.LayerNormalization()(attention + inputs)  # Add residual connection

    # Feed-forward network
    ff = layers.Dense(ff_units, activation='relu')(attention)
    ff = layers.Dense(inputs.shape[-1])(ff)
    ff = layers.LayerNormalization()(ff + attention)  # Another residual connection

    return ff


# Define the Custom CNN + DMSA Model
def create_model(input_shape=(224, 224, 3)):
    # Input layer
    inputs = layers.Input(shape=input_shape)

    # Backbone network: MobileNetV2 with pre-trained weights
    base_model = MobileNetV2(input_shape=input_shape, include_top=False, weights='imagenet')(inputs)
    base_model = layers.GlobalAveragePooling2D()(base_model)

    # Apply the Deformable Multi-Self-Attention (DMSA)
    dmsa_output = DMSA(base_model)

    # Fully connected layers for classification
    x = layers.Dense(256, activation='relu')(dmsa_output)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(4, activation='softmax')(x)  # Assuming 4 classes (glioma, meningioma, pituitary, no tumor)

    # Define the model
    model = models.Model(inputs, x)

    # Compile the model
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    return model
