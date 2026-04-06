import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

DATASET_PATH = r"dataset/asl_alphabet_train"
IMG_SIZE = 64


def preprocess_image(img):

    # Resize (critical for speed & consistency)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

    #  Noise reduction (helps camera + dataset variance)
    img = cv2.GaussianBlur(img, (3, 3), 0)

    #  Contrast enhancement (huge for hand visibility)
    img = cv2.equalizeHist(img)

    #  Normalize
    img = img.astype("float32") / 255.0

    return img


def load_images(dataset_path):
    images = []
    labels = []

    for label in sorted(os.listdir(dataset_path)):
        label_path = os.path.join(dataset_path, label)

        if not os.path.isdir(label_path):
            continue

        print(f"Loading label: {label}")

        for img_file in os.listdir(label_path):

            if not img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue

            img_path = os.path.join(label_path, img_file)

            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

            if img is None:
                print("Skipped unreadable:", img_path)
                continue

            img = preprocess_image(img)

            images.append(img)
            labels.append(label)

    print("\nFinished loading.")
    print("Total images:", len(images))

    return np.array(images), np.array(labels)



# LOAD DATASET


print("Loading dataset...")
images, labels = load_images(DATASET_PATH)

if len(images) == 0:
    print("❌ ERROR: No images loaded. Check dataset path.")
    exit()

# Add channel dimension (required for CNN)
images = images.reshape((-1, IMG_SIZE, IMG_SIZE, 1))

# Deterministic label order
unique_labels = np.array(sorted(np.unique(labels)))
num_classes = len(unique_labels)

print("\nDetected labels:", unique_labels)
print("Number of classes:", num_classes)

# Stable label → index mapping
label_to_index = {label: idx for idx, label in enumerate(unique_labels)}
labels_numeric = np.array([label_to_index[label] for label in labels])

# One-hot encoding
labels_categorical = to_categorical(labels_numeric, num_classes=num_classes)

# Train / Test Split
X_train, X_test, y_train, y_test = train_test_split(
    images,
    labels_categorical,
    test_size=0.2,
    random_state=42,
    shuffle=True,
    stratify=labels_numeric  # IMPORTANT for class balance
)

print("\nTrain shape:", X_train.shape)
print("Test shape:", X_test.shape)

# Save arrays
np.save('X_train.npy', X_train)
np.save('X_test.npy', X_test)
np.save('y_train.npy', y_train)
np.save('y_test.npy', y_test)
np.save('labels.npy', unique_labels)

print("\n✅ Preprocessing complete.")
