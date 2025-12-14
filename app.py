import tensorflow as tf
from flask import Flask, request, render_template, redirect, url_for, jsonify
import os
import numpy as np
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.efficientnet import preprocess_input 
from werkzeug.utils import secure_filename
import pandas as pd
import re 
from recommender import FoodRecommender

# -----------------------
# Globals and Constants
# -----------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
tmpl_dir = os.path.join(BASE_DIR, 'templates')
UPLOAD_FOLDER = 'static/uploads' 

app = Flask(__name__, template_folder=tmpl_dir) 
os.makedirs(os.path.join(BASE_DIR, UPLOAD_FOLDER), exist_ok=True) 
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024 

# Initialize Recommender
recommender = FoodRecommender()

# -----------------------
# Load model 
# -----------------------
MODEL_PATH = 'best_two_class_model.h5' 
tf.keras.backend.clear_session()

model_best = None 
try:
    model_best = load_model(os.path.join(BASE_DIR, MODEL_PATH), compile=False)
    print(f'Image Model successfully loaded from {MODEL_PATH}!')
except Exception as e:
    print(f"ERROR: Could not load image model. {e}")
    pass 

# -----------------------
# Data Loading & Setup
# -----------------------
# Load class names from classes.txt
with open(os.path.join(BASE_DIR, 'classes.txt'), 'r') as f:
    label = [line.strip() for line in f if line.strip()] 
nutrition_table = dict()

IMAGE_DATA_PATH = os.path.join(BASE_DIR, 'nutriotion101.xlsx') 
SEARCH_DATA_PATH = os.path.join(BASE_DIR, 'foods.csv')   

NUTRIENT_MAPPING = {
    'protein': 'Protein', 'protein(g)': 'Protein',
    'calcium': 'Calcium', 'calcium(mg)': 'Calcium',
    'fat': 'Fat', 'fats': 'Fat', 'fat(g)': 'Fat',
    'carbohydrates': 'Carbohydrates', 'carbohydr': 'Carbohydrates', 'carbs': 'Carbohydrates',
    'vitamins': 'Vitamins',
    'calories': 'Calories', 'energy kcal': 'Calories',
    'fiber': 'Fiber', 'fibre(g)': 'Fiber',
    'sugars': 'Sugars', 'freesugar(g)': 'Sugars',
    'sodium': 'Sodium', 'cholestrol(mg)': 'Sodium'
}

food_weights_db = {}

def normalize_food_name(name):
    """Normalize food name for lookup."""
    return re.sub(r'[^a-z0-9]', '', name.lower())

def load_data_from_file(filepath, nutrition_dict, weights_dict):
    """Load nutrition data from Excel or CSV."""
    if not os.path.exists(filepath): 
        print(f"WARNING: {filepath} not found.")
        return
    
    try:
        # Load the file into a DataFrame
        if filepath.endswith('.xlsx'):
            df = pd.read_excel(filepath)
        elif filepath.endswith('.csv'):
            df = pd.read_csv(filepath)
        else:
            print(f"WARNING: Unsupported file format for {filepath}")
            return
        
        # Process each row
        for idx, row in df.iterrows():
            # Get food name from various possible column names
            food_name = None
            for col in ['Food Name', 'food name', 'Food Items', 'food items', 'name', 'Name']:
                if col in df.columns:
                    food_name = str(row[col]).strip()
                    break
            
            if not food_name or food_name == 'nan':
                continue
            
            norm_name = normalize_food_name(food_name)
            nutrient_data = {}
            
            # Extract nutrient data from columns
            for col in df.columns:
                col_clean = col.strip().lower()
                if col_clean in NUTRIENT_MAPPING:
                    nutrient_data[NUTRIENT_MAPPING[col_clean]] = float(row[col]) if pd.notna(row[col]) else 0.0
            
            # Store nutrition data
            if nutrient_data:
                nutrition_dict[norm_name] = nutrient_data
            
            # Extract weight/serving size if available
            weight_val = None
            for col in ['weight', 'Weight', 'serving_size', 'Serving Size']:
                if col in df.columns and pd.notna(row[col]):
                    weight_val = row[col]
                    break
            
            if weight_val is not None:
                if norm_name not in weights_dict:
                    weights_dict[norm_name] = {'display': food_name, 'weights': []}
                weights_dict[norm_name]['weights'].append(float(weight_val))
        
        print(f"Loaded {len(nutrition_dict)} items from {filepath}")
    except Exception as e:
        print(f"ERROR loading {filepath}: {e}")

load_data_from_file(IMAGE_DATA_PATH, nutrition_table, food_weights_db)
load_data_from_file(SEARCH_DATA_PATH, nutrition_table, food_weights_db)

# -----------------------
# Logic Helpers
# -----------------------
def scale_nutrition_data(data_100g, serving_weight_g):
    """Scales nutrient values."""
    if not data_100g: return {}
    factor = (serving_weight_g / 100.0) if serving_weight_g > 0 else 0.0
    return {k: v * factor for k, v in data_100g.items()}

def get_macro_nutrition(results_pack):
    """Calculates totals for the Pie Chart and Summary."""
    macro_sums = {
        'Protein': 0.0, 'Fat': 0.0, 'Carbohydrates': 0.0, 
        'Calories': 0.0, 'Calcium': 0.0, 'Vitamins': 0.0,
        'Fiber': 0.0, 'Sugars': 0.0, 'Sodium': 0.0
    }
    valid_count = 0

    for p in results_pack:
        if p.get('nutrition'):
            valid_count += 1
            for nut in p['nutrition']:
                name = nut['name'].split('(')[0].strip()
                if name in macro_sums: macro_sums[name] += nut['value']
    
    if valid_count > 0:
        for name in macro_sums: macro_sums[name] /= valid_count 

    if macro_sums['Calories'] > 0: total_cals = macro_sums['Calories']
    else: total_cals = (macro_sums['Protein'] * 4) + (macro_sums['Carbohydrates'] * 4) + (macro_sums['Fat'] * 9)

    macro_summary_calc = {
        'total_cals': total_cals,
        'protein_val': macro_sums['Protein'],
        'carbs_val': macro_sums['Carbohydrates'],
    }
    
    chart_data = {
        'labels': ['Protein', 'Fat', 'Carbohydrates'],
        'quantities': [
            float(f"{macro_sums['Protein']:.2f}"),
            float(f"{macro_sums['Fat']:.2f}"),
            float(f"{macro_sums['Carbohydrates']:.2f}")
        ]
    }
    
    full_nutrition_list = [{'name': k, 'value': v} for k, v in macro_sums.items() if k not in ['total_cals']]
    
    return chart_data, full_nutrition_list, macro_summary_calc

# -----------------------
# Routes
# -----------------------
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/recognize')
def recognize():
    return render_template('recognize.html', img=[])

@app.route('/api/get_food_data')
def get_food_data():
    response_data = []
    for key, info in food_weights_db.items():
        response_data.append({
            'id': key,
            'name': info['display'],
            'weights': sorted(info['weights'])
        })
    return jsonify(response_data)

@app.route('/search_text', methods=['GET'])
def search_text():
    query = request.args.get('query', '')
    try:
        weight_g = float(request.args.get('weight_g', 100.0))
        if weight_g < 0: weight_g = 100.0
    except:
        weight_g = 100.0
        
    if not query: return redirect(url_for('recognize'))

    normalized_query = normalize_food_name(query)
    found_key = None
    
    if normalized_query in nutrition_table: found_key = normalized_query
    else:
        for key in nutrition_table.keys():
            if normalized_query in key:
                found_key = key
                break
        
    if found_key:
        data_100g = nutrition_table[found_key]
        scaled = scale_nutrition_data(data_100g, weight_g)
        
        total_cals = scaled.get('Calories', 0.0)
        if total_cals == 0: total_cals = (scaled.get('Protein', 0)*4) + (scaled.get('Carbohydrates', 0)*4) + (scaled.get('Fat', 0)*9)

        result = {
            'image': None, 'full_path': None, 'food': query.title(), 'quantity': weight_g, 'result': {'Search Match': 100.0},
            'nutrition': [
                {'name': 'Calories (Est.)', 'value': total_cals},
                {'name': 'Protein', 'value': scaled.get('Protein', 0)}, 
                {'name': 'Fat', 'value': scaled.get('Fat', 0)},
                {'name': 'Carbohydrates', 'value': scaled.get('Carbohydrates', 0)},
                {'name': 'Fiber', 'value': scaled.get('Fiber', 0)},
                {'name': 'Sugars', 'value': scaled.get('Sugars', 0)},
                {'name': 'Sodium (mg)', 'value': scaled.get('Sodium', 0)},
                {'name': 'Calcium', 'value': scaled.get('Calcium', 0)},
                {'name': 'Vitamins', 'value': scaled.get('Vitamins', 0)}
            ]
        }
        chart, full, macro = get_macro_nutrition([result])
        
        # Get Recommendations
        recommendations = recommender.get_recommendations(query)
        if isinstance(recommendations, str): recommendations = [] # Handle error string
        
        return render_template('results.html', pack=[result], whole_nutrition=full, chart_data=chart, macro_calc=macro, recommendations=recommendations)
        
    else:
        print(f"Not found: {query}")
        return redirect(url_for('recognize'))

@app.route('/upload', methods=['POST'])
def upload():
    files = request.files.getlist("img")
    global pack
    pack = [] 
    for f in files:
        if f and f.filename and f.filename != '': 
            filename = str(tf.random.uniform((), maxval=100000, dtype=tf.int32).numpy()) + '_' + secure_filename(f.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            try:
                f.save(os.path.join(BASE_DIR, filepath))
                pack.append({'image': '/' + filepath.replace("\\", "/"), 'full_path': os.path.join(BASE_DIR, filepath), 'quantity': 100}) 
            except: pass
    if pack: return redirect(url_for('predict'))
    else: return redirect(url_for('recognize'))

@app.route('/predict')
def predict():
    global pack
    if 'pack' not in globals() or pack is None:
        pack = []

    results_pack = []
    
    if not pack: return redirect(url_for('recognize'))
    
    if model_best is None:
        for p in pack:
             p['food'] = 'Model Error'
             p['result'] = {'Error': 100.0}
             p['nutrition'] = [{'name': 'Info Missing', 'value': 0.0}]
             results_pack.append(p)
        pass

    for p in pack:
        full_path = p.get('full_path')
        top_label = 'Unknown' 
        weight_g = p.get('quantity', 100) 

        if model_best and full_path and os.path.exists(full_path):
            try:
                pred_img = image.load_img(full_path, target_size=(224, 224))
                pred_img = preprocess_input(np.expand_dims(image.img_to_array(pred_img), axis=0))
                pred = model_best.predict(pred_img)[0]
                
                top_idx = pred.argmax()
                top_label = label[top_idx]
                confidence = float(pred[top_idx] * 100)
                
                p['result'] = {top_label: confidence}
            except: pass
        
        p['food'] = top_label
        p['quantity'] = weight_g
        norm_label = normalize_food_name(top_label)
        
        if norm_label in nutrition_table:
            s = scale_nutrition_data(nutrition_table[norm_label], weight_g)
            cals = s.get('Calories', 0)
            if cals == 0: cals = (s.get('Protein', 0)*4) + (s.get('Carbohydrates', 0)*4) + (s.get('Fat', 0)*9)
            p['nutrition'] = [
                {'name': 'Calories (Est.)', 'value': cals},
                {'name': 'Protein', 'value': s.get('Protein', 0)},
                {'name': 'Fat', 'value': s.get('Fat', 0)},
                {'name': 'Carbohydrates', 'value': s.get('Carbohydrates', 0)},
                {'name': 'Fiber', 'value': s.get('Fiber', 0)},
                {'name': 'Sugars', 'value': s.get('Sugars', 0)},
                {'name': 'Sodium (mg)', 'value': s.get('Sodium', 0)},
                {'name': 'Calcium', 'value': s.get('Calcium', 0)},
                {'name': 'Vitamins', 'value': s.get('Vitamins', 0)}
            ]
        else:
            p['nutrition'] = [
                {'name': 'Calories (Est.)', 'value': 0.0},
                {'name': 'Protein', 'value': 0.0},
                {'name': 'Fat', 'value': 0.0},
                {'name': 'Carbohydrates', 'value': 0.0},
                {'name': 'Fiber', 'value': 0.0},
                {'name': 'Sugars', 'value': 0.0},
                {'name': 'Sodium (mg)', 'value': 0.0},
                {'name': 'Calcium', 'value': 0.0},
                {'name': 'Vitamins', 'value': 0.0}
            ]
        results_pack.append(p)
    
    chart, full, macro = get_macro_nutrition(results_pack)
    
    # Recommendations disabled for image predictions as per user request
    recommendations = []

    return render_template('results.html', pack=results_pack, whole_nutrition=full, chart_data=chart, macro_calc=macro, recommendations=recommendations)

@app.route('/calorie_calculator')
def calorie_calculator():
    return render_template('calorie_calculator.html')

@app.route('/calculate_calories', methods=['POST'])
def calculate_calories():
    gender = request.form.get('gender')
    age = int(request.form.get('age'))
    weight = float(request.form.get('weight'))
    height = float(request.form.get('height'))
    activity = request.form.get('activity')
    
    user_data_path = os.path.join(BASE_DIR, 'user_nutritional_data.csv')
    
    if not os.path.exists(user_data_path):
        return "User nutritional data file not found", 404
    
    df = pd.read_csv(user_data_path)
    
    # Primary matching
    matches = df[
        (df['Gender'] == gender) &
        (df['Age'] >= age - 3) & (df['Age'] <= age + 3) &
        (df['Weight'] >= weight - 5) & (df['Weight'] <= weight + 5) &
        (df['Height'] >= height - 5) & (df['Height'] <= height + 5) &
        (df['Physical exercise'] == activity)
    ]
    
    # Broadened matching if no results
    if matches.empty:
        matches = df[
            (df['Gender'] == gender) &
            (df['Age'] >= age - 5) & (df['Age'] <= age + 5) &
            (df['Weight'] >= weight - 10) & (df['Weight'] <= weight + 10) &
            (df['Height'] >= height - 10) & (df['Height'] <= height + 10)
        ]
    
    # BMR fallback if still no results
    if matches.empty:
        if gender == 'Male':
            bmr = 10 * weight + 6.25 * height - 5 * age + 5
        else:
            bmr = 10 * weight + 6.25 * height - 5 * age - 161
        
        activity_multipliers = {
            'Low': 1.2,
            'Moderate': 1.55,
            'High': 1.725
        }
        
        calories = bmr * activity_multipliers.get(activity, 1.2)
        carbs = (calories * 0.4) / 4
        protein = (calories * 0.3) / 4
        fat = (calories * 0.3) / 9
    else:
        avg_row = matches.mean(numeric_only=True)
        calories = avg_row['Calories']
        carbs = avg_row['Carbs']
        protein = avg_row['Proteins']
        fat = avg_row['Fats']
        bmr = avg_row['BMR']
    
    return render_template('calorie_results.html',
                         gender=gender,
                         age=age,
                         weight=weight,
                         height=height,
                         activity=activity,
                         bmr=round(bmr, 2) if 'bmr' in locals() else round(calories / 1.2, 2),
                         calories=round(calories, 2),
                         carbs=round(carbs, 2),
                         protein=round(protein, 2),
                         fat=round(fat, 2))

if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0', port=5000)
