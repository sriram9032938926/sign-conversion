import numpy as np
from tensorflow.keras.models import load_model

print("Loading test data...")
X_test = np.load('X_test.npy')
y_test = np.load('y_test.npy')

print("Loading trained model...")
model = load_model("asl_model.h5")   
print("Evaluating...")
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)

print(f"\n Test Accuracy: {accuracy:.4f}")
print(f"Test Loss: {loss:.4f}")
