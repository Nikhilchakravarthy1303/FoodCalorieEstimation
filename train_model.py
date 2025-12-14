# train_model.py - 11 CLASS FOOD IMAGE RECOGNITION

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

# -----------------------
# Configuration
# -----------------------
DATASET_PATH = '.'
MODEL_SAVE_NAME = 'food11_efficientnet_classifier.h5'
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 50
INITIAL_EPOCHS = 10
DROPOUT_RATE = 0.5

# Load class names from classes.txt
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
classes_path = os.path.join(BASE_DIR, 'classes.txt')
with open(classes_path, 'r') as f:
    TARGET_CLASSES = [line.strip() for line in f if line.strip()]
NUM_CLASSES = len(TARGET_CLASSES)

# Callbacks
checkpoint_filepath = 'best_eleven_class_model.h5'
model_checkpoint_callback = ModelCheckpoint(
    filepath=checkpoint_filepath,
    save_weights_only=False,
    monitor='val_accuracy',
    mode='max',
    save_best_only=True
)
early_stopping_callback = EarlyStopping(
    monitor='val_loss',
    patience=10,
    mode='min',
    restore_best_weights=True
)
callbacks_list = [model_checkpoint_callback, early_stopping_callback]

# Data generators
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.3,
    horizontal_flip=True,
    fill_mode='nearest'
)
val_datagen = ImageDataGenerator(rescale=1./255)

try:
    train_generator = train_datagen.flow_from_directory(
        os.path.join(DATASET_PATH, 'training'),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        classes=TARGET_CLASSES,
        shuffle=True
    )
    validation_generator = val_datagen.flow_from_directory(
        os.path.join(DATASET_PATH, 'validation'),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        classes=TARGET_CLASSES
    )
except Exception as e:
    print('\n--- ERROR: Could not load dataset ---')
    print(f"Please ensure 'training' and 'validation' contain subfolders for: {TARGET_CLASSES}")
    print(f"Error details: {e}\n")
    exit()

# --------------------
# Class weight calculation
# --------------------
def calculate_class_weights(generator):
    counter = generator.classes
    class_indices = generator.class_indices
    idx_to_class = {v: k for k, v in class_indices.items()}
    total_samples = len(counter)
    n_classes = len(np.unique(counter))
    print('\n--- Training Set Class Distribution ---')
    class_counts = {idx_to_class[i]: np.count_nonzero(counter == i) for i in range(n_classes)}
    print(f"Raw Counts: {class_counts}")
    class_weights = {}
    for i in range(n_classes):
        count = class_counts[idx_to_class[i]]
        weight = 0.0 if count == 0 else total_samples / (n_classes * count)
        class_weights[i] = weight
        print(f"Class '{idx_to_class[i]}' (Weight): {weight:.2f}")
    return class_weights

print('\n--- Calculating Class Weights ---')
if train_generator.samples > 0:
    class_weights = calculate_class_weights(train_generator)
else:
    print('Warning: No training samples found. Aborting.')
    exit()

# --------------------
# Model architecture
# --------------------
print('\nBuilding EfficientNetB0 model...')
base_model = EfficientNetB0(
    include_top=False,
    weights='imagenet',
    input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)
)
# Phase 1: train top layers only
base_model.trainable = False
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(512, activation='relu')(x)
x = Dropout(DROPOUT_RATE)(x)
predictions = Dense(NUM_CLASSES, activation='softmax')(x)
model = Model(inputs=base_model.input, outputs=predictions)
model.compile(
    optimizer=Adam(learning_rate=1e-3),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
print('\n--- Starting Phase 1 (10 Epochs): Training Custom Layers ---')
model.fit(
    train_generator,
    epochs=INITIAL_EPOCHS,
    validation_data=validation_generator,
    class_weight=class_weights,
    callbacks=callbacks_list
)
# Phase 2: fine‑tune
base_model.trainable = True
for layer in base_model.layers[:len(base_model.layers)//2]:
    layer.trainable = False
model.compile(
    optimizer=Adam(learning_rate=5e-6),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
print(f"\n--- Starting Phase 2 ({EPOCHS - INITIAL_EPOCHS} Epochs): Fine‑Tuning EfficientNet ---")
model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=validation_generator,
    initial_epoch=INITIAL_EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks_list
)
# Save final model
try:
    model.load_weights(checkpoint_filepath)
    print(f"\nLoaded best weights from {checkpoint_filepath} for final save.")
except Exception:
    print("\nCould not load best weights. Saving final epoch model.")
model.save(MODEL_SAVE_NAME)
print(f"\n✅ Model training complete. Saved as {MODEL_SAVE_NAME}")