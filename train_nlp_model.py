import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, Bidirectional
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import os

# 1. Load Data
print("Loading data...")
try:
    df = pd.read_csv('foods.csv')
    print(f"Data loaded. Shape: {df.shape}")
except FileNotFoundError:
    print("Error: foods.csv not found.")
    exit()

# Handle potential missing values
df = df.dropna()

# Separate Input (Food Items) and Output (Nutritional Values)
# Assuming the first column is 'Food Items' and the rest are nutritional values
input_text = df.iloc[:, 0].astype(str).tolist()
target_values = df.iloc[:, 1:].values
target_columns = df.columns[1:]

print(f"Input examples: {input_text[:5]}")
print(f"Target columns: {target_columns.tolist()}")

# 2. Preprocessing

# Text Preprocessing
vocab_size = 1000
embedding_dim = 64
max_length = 20
trunc_type = 'post'
padding_type = 'post'
oov_tok = "<OOV>"

tokenizer = Tokenizer(num_words=vocab_size, oov_token=oov_tok)
tokenizer.fit_on_texts(input_text)
word_index = tokenizer.word_index
print(f"Vocabulary size: {len(word_index)}")

sequences = tokenizer.texts_to_sequences(input_text)
padded_sequences = pad_sequences(sequences, maxlen=max_length, padding=padding_type, truncating=trunc_type)

# Target Preprocessing (Normalization)
scaler = MinMaxScaler()
scaled_targets = scaler.fit_transform(target_values)

# Split Data
X_train, X_val, y_train, y_val = train_test_split(padded_sequences, scaled_targets, test_size=0.2, random_state=42)

# 3. Build Model
model = Sequential([
    Embedding(vocab_size, embedding_dim, input_length=max_length),
    Bidirectional(LSTM(64, return_sequences=True)),
    Dropout(0.2),
    Bidirectional(LSTM(32)),
    Dense(64, activation='relu'),
    Dense(len(target_columns), activation='linear') # Linear activation for regression
])

model.compile(loss='mse', optimizer='adam', metrics=['mae'])
model.summary()

# 4. Train Model
epochs = 50
batch_size = 32
print(f"Training for {epochs} epochs...")
history = model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, validation_data=(X_val, y_val), verbose=1)

# 5. Visualization
plt.figure(figsize=(12, 5))

# Plot Loss
plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Training and Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss (MSE)')
plt.legend()

# Plot MAE
plt.subplot(1, 2, 2)
plt.plot(history.history['mae'], label='Training MAE')
plt.plot(history.history['val_mae'], label='Validation MAE')
plt.title('Training and Validation MAE')
plt.xlabel('Epochs')
plt.ylabel('MAE')
plt.legend()

plt.tight_layout()
plt.savefig('training_loss_visualization.png')
print("Loss visualization saved as 'training_loss_visualization.png'")
# plt.show() # Uncomment if running in an environment that supports display

# 6. Prediction Function
def predict_nutrition(food_name):
    print(f"\nPredicting nutrition for: '{food_name}'")
    seq = tokenizer.texts_to_sequences([food_name])
    padded = pad_sequences(seq, maxlen=max_length, padding=padding_type, truncating=trunc_type)
    prediction_scaled = model.predict(padded)
    prediction = scaler.inverse_transform(prediction_scaled)
    
    # Create a dictionary for better readability
    result = dict(zip(target_columns, prediction[0]))
    
    print("-" * 30)
    for nutrient, value in result.items():
        print(f"{nutrient}: {value:.2f}")
    print("-" * 30)
    return result

# 7. Demonstrate Prediction
# Predict on a few examples from the dataset and some new ones
examples = ["Pizza", "Apple", "Chicken Sandwich", "Chocolate Cake"]
for ex in examples:
    predict_nutrition(ex)

print("\nScript completed successfully.")
