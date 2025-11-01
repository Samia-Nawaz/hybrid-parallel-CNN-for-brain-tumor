import tensorflow as tf
import matplotlib.pyplot as plt
from data_loader import load_data
from model import create_model

def train_model():
    # Load and preprocess the data
    X_train, X_val, X_test, y_train, y_val, y_test = load_data()

    # Create the model
    model = create_model(input_shape=(224, 224, 3))

    # Train the model
    history = model.fit(X_train, y_train, epochs=10, batch_size=16, validation_data=(X_val, y_val))

    # Evaluate the model
    loss, accuracy = model.evaluate(X_test, y_test)
    print(f"Test accuracy: {accuracy:.4f}")

    # Plot training history
    plt.figure(figsize=(8, 6))
    plt.plot(history.history['accuracy'], label='Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.show()

if __name__ == '__main__':
    train_model()
