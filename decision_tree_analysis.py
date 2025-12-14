# decision_tree_analysis.py

import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
import matplotlib.pyplot as plt
import os
import numpy as np

# --- 1. Load Data ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
excel_path = os.path.join(BASE_DIR, 'nutriotion101.xlsx')

# Define feature names based on your Excel sheet columns
FEATURE_COLUMNS = ['Protein', 'Fat', 'Carbohydrates']
TARGET_FEATURE = 'Fat' # Classify based on Fat density

try:
    df = pd.read_excel(excel_path)
    
    # Ensure correct column name for Carbs 
    carb_col = 'Carbohydrates' if 'Carbohydrates' in df.columns else 'Carbohydrates'
    FEATURE_COLUMNS[2] = carb_col 
    
    # Select features (X) for the Decision Tree
    X = df[FEATURE_COLUMNS]
    
except FileNotFoundError:
    print(f"Error: Nutrition file not found at {excel_path}.")
    exit()
except KeyError as e:
    print(f"Error: Missing column in Excel file: {e}. Ensure headers are correct: {FEATURE_COLUMNS}")
    exit()

# --- 2. Create Target Variable (Y) for Classification ---
# We classify based on Fat Density (High vs. Low Fat)
FAT_THRESHOLD = 5.0
df['Fat_Class'] = np.where(df[TARGET_FEATURE] > FAT_THRESHOLD, 'High Fat', 'Low Fat')
Y = df['Fat_Class']

print(f"Dataset prepared for Decision Tree Classification:")
print(f"Target distribution (Threshold > {FAT_THRESHOLD}g): \n{Y.value_counts()}\n")


# --- 3. Train the Decision Tree (CART Algorithm) ---
# max_depth=3 used for visualization simplicity (Regularization Hyperparameter)
model = DecisionTreeClassifier(max_depth=3, random_state=42, criterion='gini')
model.fit(X, Y)

print("✅ Decision Tree Training Complete.")

# --- 4. Visualization: Decision Tree Graph (Flowchart) ---
plt.figure(figsize=(15, 10))
plot_tree(
    model,
    feature_names=FEATURE_COLUMNS,
    class_names=model.classes_,
    filled=True,
    rounded=True,
    fontsize=10
)
plt.title("Decision Tree Visualization for Food Fat Classification", fontsize=16)

# Save the visualization as an image
plt.savefig(os.path.join(BASE_DIR, 'decision_tree_visualization.png'))
print("\n✅ Decision Tree Visualization saved as 'decision_tree_visualization.png'")

# Display the visualization graph window
plt.show() 

# --- 5. Text-Based Tree Structure ---
print("\n--- Text-Based Tree Structure (Model Logic) ---")
r = export_text(model, feature_names=FEATURE_COLUMNS)
print(r)