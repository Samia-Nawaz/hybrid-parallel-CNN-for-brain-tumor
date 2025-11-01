import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

def load_data():
    # Replace this with actual dataset loading code
    X = np.random.rand(100, 224, 224, 3)  # Dummy image data
    y = np.random.randint(0, 4, 100)  # Dummy labels for 4 classes

    # Split the data into train, validation, and test sets
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

    # Convert labels to one-hot encoding
    y_train = tf.keras.utils.to_categorical(y_train, num_classes=4)
    y_val = tf.keras.utils.to_categorical(y_val, num_classes=4)
    y_test = tf.keras.utils.to_categorical(y_test, num_classes=4)

    return X_train, X_val, X_test, y_train, y_val, y_test
