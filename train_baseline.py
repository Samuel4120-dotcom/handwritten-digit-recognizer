import os
import time
import joblib
import numpy as np
from tensorflow import keras
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

os.makedirs("models", exist_ok=True)

print("Loading MNIST dataset...")
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

x_train_flat = x_train.reshape(-1, 784).astype("float32") / 255.0
x_test_flat = x_test.reshape(-1, 784).astype("float32") / 255.0

print("\nTraining K-Nearest Neighbors (KNN)...")
start_knn = time.time()
knn_model = KNeighborsClassifier(n_neighbors=3, n_jobs=-1)
knn_model.fit(x_train_flat, y_train)
knn_preds = knn_model.predict(x_test_flat)
knn_acc = accuracy_score(y_test, knn_preds)
knn_time = time.time() - start_knn
print(f"KNN Test Accuracy: {knn_acc * 100:.2f}% (Time: {knn_time:.1f}s)")

joblib.dump(knn_model, "models/knn_model.pkl", compress=3)
print("Saved models/knn_model.pkl")

print("\nTraining Random Forest...")
start_rf = time.time()
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf_model.fit(x_train_flat, y_train)
rf_preds = rf_model.predict(x_test_flat)
rf_acc = accuracy_score(y_test, rf_preds)
rf_time = time.time() - start_rf
print(f"Random Forest Test Accuracy: {rf_acc * 100:.2f}% (Time: {rf_time:.1f}s)")

joblib.dump(rf_model, "models/rf_model.pkl", compress=3)
print("Saved models/rf_model.pkl")

