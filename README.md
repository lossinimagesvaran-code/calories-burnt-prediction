Calories Burnt Prediction

A machine learning project to predict calories burnt during exercise using XGBoost Regressor.

Project Overview

This project predicts the number of calories burnt based on exercise and personal characteristics. The model uses XGBoost Regressor for accurate predictions.

Dataset

The project uses two datasets that need to be combined:

1. `exercise.csv` - Contains exercise and personal information:
   - User_ID: Unique identifier
   - Gender: Male/Female
   - Age: Age in years
   - Height: Height in cm
   - Weight: Weight in kg
   - Duration: Exercise duration in minutes
   - Heart_Rate: Heart rate during exercise
   - Body_Temp: Body temperature during exercise

2. `calories.csv` - Contains calories burnt:
   - User_ID: Unique identifier
   - Calories: Calories burnt

Dataset Source: Kaggle - Calories Burnt Prediction Dataset

Usage
Training the Model - python train_calories_model.py
This will:
- Load and combine the datasets
- Perform exploratory data analysis
- Train an XGBoost Regressor model
- Save the trained model
- Display model performance metrics

Making Predictions - python calories_prediction.py
Run the prediction script to:
- Load the trained model
- Make predictions on test data
- Show sample predictions