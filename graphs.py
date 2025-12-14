import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# -----------------------
# Configuration
# -----------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_MODEL_PATH = os.path.join(BASE_DIR, 'best_two_class_model.h5')
DATASET_PATH = BASE_DIR
VALIDATION_DIR = os.path.join(DATASET_PATH, 'validation')
EXCEL_PATH = os.path.join(BASE_DIR, 'nutriotion101.xlsx')
CLASSES_FILE = os.path.join(BASE_DIR, 'classes.txt')

# -----------------------
# Helper: Plot Confusion Matrix
# -----------------------
def plot_confusion_matrix(cm, classes, title, filename):
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    save_path = os.path.join(BASE_DIR, filename)
    plt.savefig(save_path)
    print(f"Saved confusion matrix to {save_path}")
    plt.close()

def plot_metrics(report, title, filename):
    """Plots Precision, Recall, and F1-Score from a classification report dictionary."""
    # Filter out 'accuracy', 'macro avg', 'weighted avg' to focus on classes
    classes = [k for k in report.keys() if k not in ['accuracy', 'macro avg', 'weighted avg']]
    metrics = ['precision', 'recall', 'f1-score']
    
    data = {metric: [report[cls][metric] for cls in classes] for metric in metrics}
    
    x = np.arange(len(classes))
    width = 0.25
    
    plt.figure(figsize=(10, 6))
    
    for i, metric in enumerate(metrics):
        plt.bar(x + i*width, data[metric], width, label=metric.capitalize())
        
    plt.xlabel('Classes')
    plt.ylabel('Score')
    plt.title(title)
    plt.xticks(x + width, classes, rotation=45)
    plt.legend()
    plt.ylim(0, 1.1)
    plt.tight_layout()
    
    save_path = os.path.join(BASE_DIR, filename)
    plt.savefig(save_path)
    print(f"Saved metrics graph to {save_path}")
    plt.close()

# -----------------------
# 1. Image Model Evaluation
# -----------------------
def evaluate_image_model():
    print("\n--- Starting Image Model Evaluation ---")
    
    if not os.path.exists(IMAGE_MODEL_PATH):
        print(f"❌ Model file not found: {IMAGE_MODEL_PATH}")
        return

    if not os.path.exists(VALIDATION_DIR):
        print(f"❌ Validation directory not found: {VALIDATION_DIR}")
        return

    # Load Classes
    if os.path.exists(CLASSES_FILE):
        with open(CLASSES_FILE, 'r') as f:
            target_classes = [line.strip() for line in f if line.strip()]
    else:
        print("⚠️ classes.txt not found, attempting to infer from validation dir.")
        target_classes = sorted(os.listdir(VALIDATION_DIR))
    
    print(f"Classes: {target_classes}")

    # Load Model
    try:
        model = load_model(IMAGE_MODEL_PATH, compile=False)
        print("Model loaded successfully.")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return

    # Data Generator
    # Using rescale=1./255 to match typical training setup seen in train_model.py
    val_datagen = ImageDataGenerator(rescale=1./255)

    try:
        validation_generator = val_datagen.flow_from_directory(
            VALIDATION_DIR,
            target_size=(224, 224),
            batch_size=32,
            class_mode='categorical',
            classes=target_classes,
            shuffle=False  # Important for confusion matrix!
        )
    except Exception as e:
        print(f"❌ Error creating data generator: {e}")
        return

    if validation_generator.samples == 0:
        print("❌ No validation samples found.")
        return

    # Predict
    print("Generating predictions...")
    Y_pred = model.predict(validation_generator)
    y_pred = np.argmax(Y_pred, axis=1)
    y_true = validation_generator.classes

    # Metrics
    print("\n--- Image Model Classification Report ---")
    report_dict = classification_report(y_true, y_pred, target_names=target_classes, output_dict=True)
    print(classification_report(y_true, y_pred, target_names=target_classes))
    
    # Plot Metrics
    plot_metrics(report_dict, 'Image Model Metrics by Class', 'image_metrics_graph.png')

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plot_confusion_matrix(cm, target_classes, 'Image Model Confusion Matrix', 'image_confusion_matrix.png')

# -----------------------
# 2. Tabular (Text-Based) Model Evaluation
# -----------------------
def evaluate_tabular_model():
    print("\n--- Starting Tabular/NLP Model Evaluation ---")
    
    if not os.path.exists(EXCEL_PATH):
        print(f"❌ Excel file not found: {EXCEL_PATH}")
        return

    try:
        df = pd.read_excel(EXCEL_PATH)
    except Exception as e:
        print(f"❌ Error reading Excel file: {e}")
        return

    # Feature Engineering (matching random_forest_analysis.py)
    feature_columns = ['Protein', 'Fat', 'Carbohydrates']
    target_feature = 'Fat'
    
    # Handle column naming variations
    if 'Carbohydrates' not in df.columns and 'Carbohydrates' in df.columns: # Check logic from original file
         pass # Assume standard names for now or adjust if needed
    
    # Ensure columns exist
    missing_cols = [c for c in feature_columns if c not in df.columns]
    if missing_cols:
        print(f"❌ Missing columns in Excel: {missing_cols}")
        return

    X = df[feature_columns]
    
    # Create Target Variable (High Fat vs Low Fat)
    FAT_THRESHOLD = 5.0
    df['Fat_Class'] = np.where(df[target_feature] > FAT_THRESHOLD, 'High Fat', 'Low Fat')
    Y = df['Fat_Class']

    # Split Data
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.3, random_state=42, stratify=Y
    )

    # Train Model
    print("Training Random Forest Classifier...")
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, Y_train)

    # Predict
    y_pred = clf.predict(X_test)
    classes = clf.classes_

    # Metrics
    print("\n--- Tabular Model Classification Report ---")
    report_dict = classification_report(Y_test, y_pred, output_dict=True)
    print(classification_report(Y_test, y_pred))
    
    # Plot Metrics
    plot_metrics(report_dict, 'Tabular Model Metrics by Class', 'text_metrics_graph.png')
    
    # Precision, Recall, F1 for specific classes (Example)
    precision, recall, f1, _ = precision_recall_fscore_support(Y_test, y_pred, average='weighted')
    print(f"Weighted Precision: {precision:.2f}")
    print(f"Weighted Recall: {recall:.2f}")
    print(f"Weighted F1 Score: {f1:.2f}")

    # Confusion Matrix
    cm = confusion_matrix(Y_test, y_pred, labels=classes)
    plot_confusion_matrix(cm, classes, 'Tabular Data Confusion Matrix (Fat Classification)', 'text_confusion_matrix.png')

if __name__ == "__main__":
    evaluate_image_model()
    evaluate_tabular_model()
