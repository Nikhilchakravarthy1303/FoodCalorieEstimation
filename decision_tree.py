import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, plot_tree, export_text
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
import os
import cv2
import glob

# Configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
NUTRITION_FILE = os.path.join(BASE_DIR, 'nutriotion101.xlsx')
USER_DATA_FILE = os.path.join(BASE_DIR, 'user_nutritional_data.csv')
VALIDATION_DIR = os.path.join(BASE_DIR, 'validation')
OUTPUT_DIR = BASE_DIR # Save outputs to root for now

class FoodDecisionTreeAnalyzer:
    def __init__(self):
        print("Initializing Food Decision Tree Analyzer...")

    # ---------------------------------------------------------
    # 1. Text-Based Analysis (Nutrition Data)
    # ---------------------------------------------------------
    def analyze_text_data(self):
        print("\n--- 1. Starting Text-Based Analysis (Nutrition Data) ---")
        if not os.path.exists(NUTRITION_FILE):
            print(f"Error: File not found at {NUTRITION_FILE}")
            return

        try:
            df = pd.read_excel(NUTRITION_FILE)
            
            # Feature Selection
            feature_cols = ['Protein', 'Fat', 'Carbohydrates']
            # Handle potential column name variations
            if 'Carbohydrates' not in df.columns:
                # Try to find a similar column
                for col in df.columns:
                    if 'carb' in col.lower():
                        df.rename(columns={col: 'Carbohydrates'}, inplace=True)
                        break
            
            # Check if columns exist
            missing = [c for c in feature_cols if c not in df.columns]
            if missing:
                print(f"Missing columns for text analysis: {missing}")
                return

            X = df[feature_cols].fillna(0)
            
            # Create Target: High vs Low Fat
            # Threshold: 5g of fat
            df['Fat_Class'] = np.where(df['Fat'] > 5.0, 'High Fat', 'Low Fat')
            Y = df['Fat_Class']

            # Train/Test Split
            X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

            # Train Model
            clf = DecisionTreeClassifier(max_depth=3, random_state=42)
            clf.fit(X_train, y_train)

            # Evaluate
            y_pred = clf.predict(X_test)
            acc = accuracy_score(y_test, y_pred)
            print(f"Text Model Accuracy: {acc:.2f}")
            print("Classification Report:\n", classification_report(y_test, y_pred))

            # Visualize
            plt.figure(figsize=(12, 8))
            plot_tree(clf, feature_names=feature_cols, class_names=clf.classes_, filled=True, rounded=True)
            plt.title("Decision Tree: Food Fat Classification (Text Data)")
            save_path = os.path.join(OUTPUT_DIR, 'dt_text_analysis.png')
            plt.savefig(save_path)
            print(f"Visualization saved to {save_path}")
            plt.close()

        except Exception as e:
            print(f"Error in text analysis: {e}")

    # ---------------------------------------------------------
    # 2. Image-Based Analysis (Pixel Data)
    # ---------------------------------------------------------
    def analyze_image_data(self):
        print("\n--- 2. Starting Image-Based Analysis (Pixel Data) ---")
        if not os.path.exists(VALIDATION_DIR):
            print(f"Validation directory not found at {VALIDATION_DIR}")
            return

        image_data = []
        labels = []
        class_names = []

        # Walk through validation directory
        # Structure: validation/ClassName/image.jpg
        try:
            subdirs = [d for d in os.listdir(VALIDATION_DIR) if os.path.isdir(os.path.join(VALIDATION_DIR, d))]
            class_names = sorted(subdirs)
            
            print(f"Found classes: {class_names}")
            
            for label_idx, class_name in enumerate(class_names):
                class_dir = os.path.join(VALIDATION_DIR, class_name)
                image_files = glob.glob(os.path.join(class_dir, "*.*"))
                
                # Limit images per class for speed/memory if needed, e.g., [:50]
                for img_path in image_files:
                    try:
                        # Read and Resize
                        img = cv2.imread(img_path)
                        if img is None: continue
                        
                        # Resize to small size for DT (e.g., 64x64) to avoid massive feature space
                        img = cv2.resize(img, (64, 64))
                        
                        # Flatten: (64, 64, 3) -> 12288 features
                        img_flat = img.flatten()
                        
                        image_data.append(img_flat)
                        labels.append(class_name)
                    except Exception as e:
                        pass
            
            if not image_data:
                print("No images found for analysis.")
                return

            X = np.array(image_data)
            Y = np.array(labels)
            
            print(f"Processed {len(X)} images with {X.shape[1]} features each.")

            # Train/Test Split
            X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

            # Train Model
            # Limit depth to prevent overfitting on pixels and for visualization
            clf = DecisionTreeClassifier(max_depth=4, random_state=42) 
            clf.fit(X_train, y_train)

            # Evaluate
            y_pred = clf.predict(X_test)
            acc = accuracy_score(y_test, y_pred)
            print(f"Image Model Accuracy: {acc:.2f}")
            print("Classification Report:\n", classification_report(y_test, y_pred))

            # Visualize
            plt.figure(figsize=(20, 10))
            plot_tree(clf, class_names=clf.classes_, filled=True, rounded=True, max_depth=3, fontsize=8)
            plt.title("Decision Tree: Food Image Classification (Pixel Data)")
            save_path = os.path.join(OUTPUT_DIR, 'dt_image_analysis.png')
            plt.savefig(save_path)
            print(f"Visualization saved to {save_path}")
            plt.close()

        except Exception as e:
            print(f"Error in image analysis: {e}")

    # ---------------------------------------------------------
    # 3. Calorie Detector Analysis (User Data)
    # ---------------------------------------------------------
    def analyze_calorie_data(self):
        print("\n--- 3. Starting Calorie Detector Analysis (User Data) ---")
        if not os.path.exists(USER_DATA_FILE):
            print(f"User data file not found at {USER_DATA_FILE}")
            return

        try:
            df = pd.read_csv(USER_DATA_FILE)
            
            # Features: Age, Weight, Height
            # Target: Calories (Regression) or Calorie Level (Classification)
            
            # Let's do Classification for better Tree Visualization: "High Needs" vs "Low Needs"
            # Or we can do Regression to predict exact calories.
            # The user asked for "Analysis", usually classification trees are easier to interpret visually.
            # Let's do a Regression Tree to predict Calories, it's more direct for "Calorie Detector".
            
            feature_cols = ['Age', 'Weight', 'Height']
            target_col = 'Calories'
            
            # Check columns
            missing = [c for c in feature_cols + [target_col] if c not in df.columns]
            if missing:
                print(f"Missing columns for calorie analysis: {missing}")
                return

            X = df[feature_cols].fillna(0)
            Y = df[target_col].fillna(0)

            # Train/Test Split
            X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

            # Train Model (Regressor)
            reg = DecisionTreeRegressor(max_depth=3, random_state=42)
            reg.fit(X_train, y_train)

            # Evaluate
            y_pred = reg.predict(X_test)
            mse = mean_squared_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            print(f"Calorie Model MSE: {mse:.2f}")
            print(f"Calorie Model R2 Score: {r2:.2f}")

            # Visualize
            plt.figure(figsize=(15, 10))
            plot_tree(reg, feature_names=feature_cols, filled=True, rounded=True, fontsize=10)
            plt.title("Decision Tree: Calorie Prediction (User Demographics)")
            save_path = os.path.join(OUTPUT_DIR, 'dt_calorie_analysis.png')
            plt.savefig(save_path)
            print(f"Visualization saved to {save_path}")
            plt.close()

        except Exception as e:
            print(f"Error in calorie analysis: {e}")

if __name__ == "__main__":
    analyzer = FoodDecisionTreeAnalyzer()
    analyzer.analyze_text_data()
    analyzer.analyze_image_data()
    analyzer.analyze_calorie_data()
    print("\nAll analyses complete.")
