# random_forest_analysis.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
# CRITICAL IMPORT: precision_recall_curve and auc for the plot
from sklearn.metrics import accuracy_score, classification_report, precision_recall_curve, auc 
import matplotlib.pyplot as plt
import os
import numpy as np

# --- 1. Load Data ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
excel_path = os.path.join(BASE_DIR, 'nutriotion101.xlsx')

FEATURE_COLUMNS = ['Protein', 'Fat', 'Carbohydrates']
TARGET_FEATURE = 'Fat' 

try:
    df = pd.read_excel(excel_path)
    carb_col = 'Carbohydrates' if 'Carbohydrates' in df.columns else 'Carbohydrates'
    FEATURE_COLUMNS[2] = carb_col 
    X = df[FEATURE_COLUMNS]
    
except FileNotFoundError:
    print(f"Error: Nutrition file not found at {excel_path}.")
    exit()
except KeyError as e:
    print(f"Error: Missing column in Excel file: {e}. Ensure headers are correct: {FEATURE_COLUMNS}")
    exit()

# --- 2. Create Target Variable (Y) ---
FAT_THRESHOLD = 5.0
df['Fat_Class'] = np.where(df[TARGET_FEATURE] > FAT_THRESHOLD, 'High Fat', 'Low Fat')
Y = df['Fat_Class']

# Split data and ensure target is numerical (required for predict_proba)
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.3, random_state=42, stratify=Y
)

# Convert string labels to binary (1 for 'High Fat', 0 for 'Low Fat')
# This is necessary because the PR curve calculation requires binary targets.
Y_test_binary = np.where(Y_test == 'High Fat', 1, 0)


# --- 3. Train the Random Forest Model ---
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, Y_train)

print("\n✅ Random Forest (Ensemble) Training Complete.")


# --- 4. Prediction and Evaluation ---
Y_pred = model.predict(X_test)
accuracy = accuracy_score(Y_test, Y_pred)

print("\n--- Evaluation Metrics ---")
print(f"Overall Accuracy: {accuracy:.2f}")
print("Detailed Classification Report:")
print(classification_report(Y_test, Y_pred))


# --- 5. Visualization 2: PRECISION-RECALL CURVE (The Professional Plot) ---

# Get probability scores for the 'High Fat' class (the positive class)
# Model predicts probabilities for both classes [P(Low Fat), P(High Fat)]
Y_scores = model.predict_proba(X_test)[:, 1] 

# Calculate Precision-Recall curve data
precision, recall, thresholds = precision_recall_curve(Y_test_binary, Y_scores)
area_under_curve = auc(recall, precision)

# --- Plotting ---
plt.figure(figsize=(8, 6))
plt.plot(recall, precision, color='#3E63DD', lw=2, 
         label=f'PR curve (area = {area_under_curve:.2f})')
plt.xlabel('Recall', fontsize=12)
plt.ylabel('Precision', fontsize=12)
plt.title('Precision-Recall Curve for High Fat Classification', fontsize=14)
plt.legend(loc="lower left")
plt.grid(True)
plt.tight_layout()

# Save and Display the PR Curve
plt.savefig(os.path.join(BASE_DIR, 'random_forest_precision_recall_curve.png'))
print("\n✅ Precision-Recall Curve saved as 'random_forest_precision_recall_curve.png'")
plt.show()