import tensorflow as tf

# Save the trained model to a file
def save_model(model, filename="brain_tumor_model.h5"):
    model.save(filename)
    print(f"Model saved as {filename}")

# Load a previously saved model
def load_model(filename="brain_tumor_model.h5"):
    model = tf.keras.models.load_model(filename)
    print(f"Model loaded from {filename}")
    return model
