import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

np.random.seed(42)
tf.random.set_seed(42)


os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)


print("Loading MNIST dataset...")
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()


x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0


x_train = np.expand_dims(x_train, -1)
x_test = np.expand_dims(x_test, -1)

print(f"Training data shape: {x_train.shape}")
print(f"Testing data shape: {x_test.shape}")


model = keras.Sequential([
    
    keras.Input(shape=(28, 28, 1)),

    
    layers.Conv2D(32, kernel_size=(3, 3), activation="relu"),
    layers.MaxPooling2D(pool_size=(2, 2)),

    
    layers.Conv2D(64, kernel_size=(3, 3), activation="relu"),
    layers.MaxPooling2D(pool_size=(2, 2)),

    
    layers.Flatten(),

    
    layers.Dropout(0.25),

    
    layers.Dense(128, activation="relu"),

    
    layers.Dense(10, activation="softmax")
])


model.summary()


model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


print("\nStarting CNN training...")
history = model.fit(
    x_train,
    y_train,
    batch_size=64,
    epochs=8,
    validation_split=0.1
)


print("\nEvaluating on test dataset...")
test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")


model_path = "models/cnn_model.keras"
model.save(model_path)
print(f"Model saved successfully to {model_path}")


plt.figure(figsize=(12, 4))


plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="Train Accuracy", marker="o")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy", marker="o")
plt.title("CNN Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)


plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="Train Loss", marker="o")
plt.plot(history.history["val_loss"], label="Validation Loss", marker="o")
plt.title("CNN Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.tight_layout()
chart_path = "results/cnn_training_curve.png"
plt.savefig(chart_path)
print(f"Training curve saved successfully to {chart_path}")