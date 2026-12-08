
import json
import numpy as np
import tensorflow as tf

from pathlib import Path
from PIL import Image
from sklearn.model_selection import train_test_split

# 1. Dataset location
DATASET_PATH = Path("GTSRB/Final_Training/Images")

# 2. Image settings
IMAGE_SIZE = (32, 32)
BATCH_SIZE = 64
EPOCHS = 10

print("Loading traffic sign dataset...", flush=True)

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset folder not found: {DATASET_PATH}"
    )

# 3. Find all 43 category folders
class_folders = sorted(
    [
        folder for folder in DATASET_PATH.iterdir()
        if folder.is_dir() and folder.name.isdigit()
    ],
    key=lambda folder: int(folder.name)
)

if len(class_folders) != 43:
    raise ValueError(
        f"Expected 43 class folders, but found {len(class_folders)}"
    )

images = []
labels = []

# 4. Load images from each category
for folder in class_folders:

    class_id = int(folder.name)

    image_files = [
        file for file in folder.iterdir()
        if file.suffix.lower() in [".ppm", ".png", ".jpg", ".jpeg"]
    ]

    print(
        f"Loading class {class_id:05d}: {len(image_files)} images",
        flush=True
    )

    for file in image_files:
        try:
            with Image.open(file) as img:
                img = img.convert("RGB")
                img = img.resize(IMAGE_SIZE)

                images.append(np.asarray(img, dtype=np.uint8))
                labels.append(class_id)

        except Exception as error:
            print(f"Skipping {file.name}: {error}", flush=True)

# 5. Convert data into NumPy arrays
X = np.array(images, dtype=np.uint8)
y = np.array(labels, dtype=np.int32)

print("\nDataset loading completed!", flush=True)
print("Total images:", len(X))
print("Total classes:", len(np.unique(y)))

if len(X) == 0:
    raise ValueError("No images were loaded. Check the dataset folder.")

# 6. Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training images:", len(X_train))
print("Testing images:", len(X_test))

# 7. Build CNN model
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(32, 32, 3)),

    tf.keras.layers.Rescaling(1.0 / 255),

    tf.keras.layers.Conv2D(
        32, (3, 3), activation="relu"
    ),
    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Conv2D(
        64, (3, 3), activation="relu"
    ),
    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.5),

    tf.keras.layers.Dense(43, activation="softmax")
])

# 8. Compile model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# 9. Train the model
print("\nStarting model training...", flush=True)

history = model.fit(
    X_train,
    y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=0.2,
    verbose=1
)

# 10. Evaluate model
print("\nEvaluating model...", flush=True)

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=1
)

print(f"\nTest Accuracy: {test_accuracy * 100:.2f}%")

# 11. Save trained model
model.save("traffic_sign_model.keras")

# 12. Save class names
class_names = [folder.name for folder in class_folders]

with open("class_names.json", "w") as file:
    json.dump(class_names, file, indent=4)

print("\nModel saved successfully!")
print("Created: traffic_sign_model.keras")
print("Created: class_names.json")
print("\nTraining completed successfully!")
