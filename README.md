# NutriLens: AI-Powered Nutritional Estimation from Photos

## Overview

NutriLens is an Artificial Intelligence project aimed at simplifying dietary tracking by estimating the nutritional content of meals directly from photographs. This project addresses the common challenge of manually logging food intake, which is often tedious and prone to inaccuracies. By leveraging computer vision and machine learning, NutriLens provides a quick and intuitive way to gain insights into one's diet, promoting healthier eating habits.

## Problem Statement

Accurate dietary tracking is crucial for managing health, weight, and specific dietary needs. However, traditional methods, such as manually entering food items and portion sizes into apps, are time-consuming and often lead to user fatigue and abandonment. This manual process can also be inaccurate due to subjective portion size estimation and lack of detailed nutritional information for complex meals. NutriLens seeks to automate and streamline this process, making nutritional tracking more accessible and less burdensome.

## Solution

NutriLens proposes an AI-driven solution that identifies food items in an image and estimates their quantity and corresponding nutritional values. The system is designed to:

1.  **Identify Food Items**: Automatically recognize different food components within a meal photograph.
2.  **Estimate Portion Sizes**: Approximate the quantity of each identified food item.
3.  **Calculate Nutritional Content**: Provide estimates for calories, macronutrients (proteins, carbohydrates, fats), and potentially micronutrients.
4.  **Simplify Tracking**: Offer a user-friendly interface where users can simply snap a photo of their meal to get instant nutritional feedback.

## Technical Approach & AI Model

### Data Collection (Simulated)

For this proof-of-concept, nutritional data is simulated using `data_simulator.py`. This script generates synthetic datasets that mimic various food items and their associated nutritional values, along with variations in estimated quantities. Key simulated attributes include:

*   **Food Item**: e.g., apple, banana, chicken breast, rice.
*   **Estimated Quantity (g)**: A simulated portion size.
*   **Nutritional Values**: Calories, protein, carbohydrates, and fat, with slight variations to simulate real-world measurement errors.

### Feature Engineering

The `food_item` categorical feature is converted into numerical representations using `LabelEncoder`. The `estimated_quantity_g` (which would ideally come from image-based portion estimation) is standardized using `StandardScaler` to ensure consistent scaling across features. The target nutritional values are also scaled for model training efficiency.

### Machine Learning Model

The core of NutriLens for nutritional estimation is a **Random Forest Regressor**. This model is chosen for its ability to handle multi-output regression tasks (predicting multiple nutritional values simultaneously) and its robustness to noisy data. In a full implementation, this would be preceded by a sophisticated computer vision model for food item detection and segmentation.

*   **Input**: Encoded food item and scaled estimated quantity.
*   **Model**: An ensemble of decision trees trained to predict multiple continuous target variables.
*   **Output**: Estimated values for calories, protein, carbohydrates, and fat.

## Installation and Setup

1.  **Clone the repository**:
    ```bash
    git clone https://github.com/OffModzKkkkj/NutriLens.git
    cd NutriLens
    ```
2.  **Create a virtual environment** (recommended):
    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```
3.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

### 1. Generate Simulated Data

Run the `data_simulator.py` script to create a synthetic dataset for training and testing:

```bash
python data_simulator.py
```

This will generate a `nutrilens_data.csv` file in the project directory.

### 2. Train and Evaluate the Model

Run the `main.py` script to load the simulated data, train the Random Forest Regressor model, evaluate its performance, and make sample predictions:

```bash
python main.py
```

## Future Enhancements

*   **Real Image Recognition**: Integrate advanced computer vision models (e.g., CNNs like YOLO or Mask R-CNN) for actual food item detection and segmentation from images.
*   **Robust Nutrient Database**: Connect to comprehensive and up-to-date nutritional databases (e.g., USDA FoodData Central) for accurate information.
*   **Portion Size Estimation**: Implement techniques for 3D reconstruction or comparative sizing to accurately estimate portion sizes from 2D images.
*   **User Interface**: Develop a mobile application or web interface for seamless photo upload and nutritional feedback.
*   **Dietary Recommendations**: Provide personalized dietary advice based on tracked intake and user goals.

## Contributing

Contributions are welcome! Please feel free to open issues or submit pull requests.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## References

[1] Simulated Food Data: Generated via `data_simulator.py`
[2] Random Forest Regressor: [Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5-32.](https://link.springer.com/article/10.1023/A:1010933404324)
