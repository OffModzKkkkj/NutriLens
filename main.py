
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import numpy as np

# Placeholder for data loading and preprocessing
def load_and_preprocess_data(filepath="nutrilens_data.csv"):
    df = pd.read_csv(filepath)
    
    # Encode food_item to numerical labels
    label_encoder_food = LabelEncoder()
    df["food_item_encoded"] = label_encoder_food.fit_transform(df["food_item"])
    
    # Features (X) and Targets (y)
    # For simplicity, we use food_item_encoded and estimated_quantity_g as features
    # In a real scenario, features would come from image analysis.
    X = df[["food_item_encoded", "estimated_quantity_g"]].values
    y = df[["calories", "protein_g", "carbs_g", "fat_g"]].values
    
    # Standardize numerical features (estimated_quantity_g)
    scaler_X = StandardScaler()
    X[:, 1] = scaler_X.fit_transform(X[:, 1].reshape(-1, 1)).flatten()

    # Standardize target nutritional values
    scaler_y = StandardScaler()
    y_scaled = scaler_y.fit_transform(y)
    
    return X, y_scaled, label_encoder_food, scaler_X, scaler_y

# Placeholder for model training
def train_model(X_train, y_train):
    # Using RandomForestRegressor for multi-output regression
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    return model

if __name__ == "__main__":
    print("NutriLens: AI for Nutritional Estimation from Photos")
    print("--------------------------------------------------")
    print("1. Simulating data...")
    try:
        from data_simulator import simulate_food_data
        simulate_food_data(num_samples=2000).to_csv("nutrilens_data.csv", index=False)
        print("Simulated data generated: nutrilens_data.csv")
    except FileNotFoundError:
        print("Error: nutrilens_data.csv not found. Please run data_simulator.py first.")
        exit()
    except Exception as e:
        print(f"Could not simulate data: {e}. Attempting to load existing data.")

    print("2. Loading and preprocessing data...")
    X, y_scaled, label_encoder_food, scaler_X, scaler_y = load_and_preprocess_data()
    print(f"Data loaded. X shape: {X.shape}, y_scaled shape: {y_scaled.shape}")

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y_scaled, test_size=0.2, random_state=42)
    print(f"Data split. Train samples: {len(X_train)}, Test samples: {len(X_test)}")

    print("3. Training model...")
    model = train_model(X_train, y_train)

    print("4. Evaluating model...")
    y_pred_scaled = model.predict(X_test)
    
    # Inverse transform to get original scale values
    y_test_original = scaler_y.inverse_transform(y_test)
    y_pred_original = scaler_y.inverse_transform(y_pred_scaled)

    print("Mean Absolute Error (MAE) for each nutrient:")
    nutrient_names = ["calories", "protein_g", "carbs_g", "fat_g"]
    for i, nutrient in enumerate(nutrient_names):
        mae = mean_absolute_error(y_test_original[:, i], y_pred_original[:, i])
        r2 = r2_score(y_test_original[:, i], y_pred_original[:, i])
        print(f"  {nutrient}: MAE = {mae:.2f}, R2 = {r2:.2f}")

    print("5. Making a sample prediction...")
    # Example: Predict for an apple (encoded as 0) with estimated quantity 150g
    sample_food_item = "apple"
    sample_quantity = 150.0
    
    # Encode food item and scale quantity
    sample_food_encoded = label_encoder_food.transform([sample_food_item])[0]
    sample_quantity_scaled = scaler_X.transform(np.array([[sample_quantity]])).flatten()[0]
    
    sample_data = np.array([[sample_food_encoded, sample_quantity_scaled]])
    
    prediction_scaled = model.predict(sample_data)
    prediction_original = scaler_y.inverse_transform(prediction_scaled)[0]
    
    print(f"Sample input: Food Item=\"{sample_food_item}\", Quantity={sample_quantity}g")
    print(f"Predicted Nutritional Values:")
    for i, nutrient in enumerate(nutrient_names):
        print(f"  {nutrient}: {prediction_original[i]:.2f}")

    print("NutriLens project setup complete. Further development is required for real image recognition and a robust nutrient database.")
