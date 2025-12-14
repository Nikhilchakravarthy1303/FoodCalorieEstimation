import pandas as pd
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import os

# Configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FOODS_FILE = os.path.join(BASE_DIR, 'foods.csv')

class FoodRecommender:
    def __init__(self):
        self.df = None
        self.model = None
        self.scaler = StandardScaler()
        self.feature_cols = ['Energy kcal', 'Protein(g)', 'Fat(g)', 'Carbs', 'Fibre(g)']
        self.load_data()
        self.train_model()

    def load_data(self):
        """Loads and preprocesses the food dataset."""
        if not os.path.exists(FOODS_FILE):
            print(f"Error: {FOODS_FILE} not found.")
            return

        try:
            self.df = pd.read_csv(FOODS_FILE)
            
            # Clean column names (strip spaces)
            self.df.columns = [c.strip() for c in self.df.columns]
            
            # Handle missing values (fill with 0)
            self.df[self.feature_cols] = self.df[self.feature_cols].fillna(0)
            
            # Normalize food names for easier searching
            self.df['Food Name Normalized'] = self.df['Food Items'].str.lower().str.replace(r'[^a-z0-9]', '', regex=True)
            
            print(f"Loaded {len(self.df)} food items.")
            
        except Exception as e:
            print(f"Error loading data: {e}")

    def train_model(self):
        """Trains the Nearest Neighbors model."""
        if self.df is None: return

        # Scale features
        X = self.df[self.feature_cols].values
        self.X_scaled = self.scaler.fit_transform(X)

        # Train KNN (Cosine Similarity is often good for this, but Euclidean on scaled data works too)
        # We use 'brute' force for exact matches on small datasets
        self.model = NearestNeighbors(n_neighbors=6, algorithm='brute', metric='euclidean')
        self.model.fit(self.X_scaled)
        print("Recommender model trained.")

    def get_recommendations(self, food_name, n_recommendations=5):
        """Finds similar foods to the input food name."""
        if self.df is None or self.model is None:
            return "Model not ready."

        # Find the food in the dataset
        norm_name = food_name.lower().replace(' ', '').replace(r'[^a-z0-9]', '')
        
        # Fuzzy match or exact match
        match = self.df[self.df['Food Name Normalized'].str.contains(norm_name, regex=False)]
        
        if match.empty:
            return f"Food '{food_name}' not found in database."
        
        # Use the first match
        food_idx = match.index[0]
        matched_food = self.df.iloc[food_idx]
        print(f"\nSelected Food: {matched_food['Food Items']}")
        print(f"Nutritional Profile: {matched_food[self.feature_cols].to_dict()}")

        # Get neighbors
        distances, indices = self.model.kneighbors([self.X_scaled[food_idx]])
        
        recommendations = []
        # Skip the first one because it's the food itself (distance 0)
        for i in range(1, len(indices[0])):
            idx = indices[0][i]
            rec_food = self.df.iloc[idx]
            recommendations.append({
                'Food': rec_food['Food Items'],
                'Calories': rec_food['Energy kcal'],
                'Protein': rec_food['Protein(g)'],
                'Fat': rec_food['Fat(g)'],
                'Carbs': rec_food['Carbs'],
                'Similarity Score': round(1 / (1 + distances[0][i]), 2) # Convert distance to similarity
            })
            
        return recommendations

if __name__ == "__main__":
    recommender = FoodRecommender()
    
    # Test with a few items
    test_foods = ["Egg", "Chicken", "Rice", "Cake"]
    
    for food in test_foods:
        print(f"\n--- Recommendations for '{food}' ---")
        recs = recommender.get_recommendations(food)
        if isinstance(recs, list):
            for r in recs:
                print(f"- {r['Food']} (Cals: {r['Calories']}, P: {r['Protein']}g, F: {r['Fat']}g)")
        else:
            print(recs)
