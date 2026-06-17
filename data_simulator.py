
import pandas as pd
import numpy as np
import random

def simulate_food_data(num_samples=1000):
    food_items = {
        "apple": {"calories": 95, "protein": 0.5, "carbs": 25, "fat": 0.3},
        "banana": {"calories": 105, "protein": 1.3, "carbs": 27, "fat": 0.4},
        "chicken_breast": {"calories": 165, "protein": 31, "carbs": 0, "fat": 3.6},
        "rice": {"calories": 130, "protein": 2.7, "carbs": 28, "fat": 0.3},
        "broccoli": {"calories": 55, "protein": 3.7, "carbs": 11, "fat": 0.6},
        "salmon": {"calories": 208, "protein": 20, "carbs": 0, "fat": 13},
        "bread": {"calories": 265, "protein": 9, "carbs": 49, "fat": 3.2},
        "egg": {"calories": 78, "protein": 6, "carbs": 0.6, "fat": 5.3},
    }

    data = []
    for _ in range(num_samples):
        item_name = random.choice(list(food_items.keys()))
        base_nutrients = food_items[item_name]
        
        # Simulate quantity variation (e.g., portion size)
        quantity_multiplier = random.uniform(0.7, 1.3) # +/- 30% variation

        # Simulate slight measurement error for nutritional values
        calories = base_nutrients["calories"] * quantity_multiplier * random.uniform(0.95, 1.05)
        protein = base_nutrients["protein"] * quantity_multiplier * random.uniform(0.95, 1.05)
        carbs = base_nutrients["carbs"] * quantity_multiplier * random.uniform(0.95, 1.05)
        fat = base_nutrients["fat"] * quantity_multiplier * random.uniform(0.95, 1.05)

        data.append({
            "food_item": item_name,
            "estimated_quantity_g": 100 * quantity_multiplier, # Assuming 100g as base for simplicity
            "calories": calories,
            "protein_g": protein,
            "carbs_g": carbs,
            "fat_g": fat
        })
    
    return pd.DataFrame(data)

if __name__ == "__main__":
    df = simulate_food_data(num_samples=2000)
    df.to_csv("nutrilens_data.csv", index=False)
    print("Simulated nutrilens_data.csv created with 2000 samples.")
    print(df.head())
