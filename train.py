import tensorflow as tf
from tensorflow import keras
from keras import layers, models
import os

# -----------------------------
# 1. Paths & Parameters
# -----------------------------
data_path = r"C:\Users\asus\Desktop\guvi\FINAL PROJECT-1\chest_xray"

img_height, img_width = 224, 224
batch_size = 32
epochs = 10  # increase later for better accuracy

# -----------------------------
# 2. Load Dataset
# -----------------------------
train_ds = tf.keras.utils.image_dataset_from_directory(
    os.path.join(data_path, "train"),
    image_size=(img_height, img_width),
    batch_size=batch_size
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    os.path.join(data_path, "val"),
    image_size=(img_height, img_width),
    batch_size=batch_size
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    os.path.join(data_path, "test"),
    image_size=(img_height, img_width),
    batch_size=batch_size
)

# Optimize loading
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)
test_ds = test_ds.prefetch(buffer_size=AUTOTUNE)

# -----------------------------
# 3. Data Augmentation
# -----------------------------
data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
])

# -----------------------------
# 4. Define Model (Transfer Learning)
# -----------------------------
base_model = keras.applications.MobileNetV2(
    input_shape=(img_height, img_width, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False  # Freeze base

model = models.Sequential([
    data_augmentation,
    layers.Rescaling(1./255),
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.3),
    layers.Dense(1, activation="sigmoid")  # Binary classification: Pneumonia / Normal
])

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.0001),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# -----------------------------
# 5. Train Model
# -----------------------------
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=epochs
)

# -----------------------------
# 6. Evaluate on Test Data
# -----------------------------
test_loss, test_acc = model.evaluate(test_ds)
print(f"✅ Test Accuracy: {test_acc:.2f}")

# -----------------------------
# 7. Save Model
# -----------------------------
model.save("best_chest_xray_model.h5")
print("🎉 Model saved as best_chest_xray_model.h5")