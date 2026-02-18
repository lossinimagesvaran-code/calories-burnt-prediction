import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
from sklearn import metrics

# Set plot style
sns.set(style="whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 12

def load_and_combine_data(calories_path, exercise_path):
    """
    Load and combine calories and exercise datasets
    
    Parameters:
    calories_path (str): Path to calories.csv
    exercise_path (str): Path to exercise.csv
    
    Returns:
    DataFrame: Combined dataset or None if error
    """
    try:
        # Load datasets
        calories = pd.read_csv(calories_path)
        exercise_data = pd.read_csv(exercise_path)
        
        print("="*70)
        print("Calories Burnt Prediction - Data Loading")
        print("="*70)
        
        print(f"\nCalories dataset shape: {calories.shape}")
        print(f"Exercise dataset shape: {exercise_data.shape}")
        
        print("\nFirst 5 rows of calories dataset:")
        print(calories.head())
        
        print("\nFirst 5 rows of exercise dataset:")
        print(exercise_data.head())
        
        # Combine datasets
        calories_data = pd.concat([exercise_data, calories['Calories']], axis=1)
        
        print(f"\nCombined dataset shape: {calories_data.shape}")
        print("\nFirst 5 rows of combined dataset:")
        print(calories_data.head())
        
        return calories_data
        
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("\nPlease download the datasets and place them in the 'data' folder:")
        print("1. calories.csv")
        print("2. exercise.csv")
        print("\nDownload from: https://www.kaggle.com/datasets/fmendes/fmendesdat263xdemos")
        return None

def explore_data(calories_data):
    """
    Perform exploratory data analysis
    
    Parameters:
    calories_data (DataFrame): Combined dataset
    """
    print("\n" + "="*70)
    print("Exploratory Data Analysis")
    print("="*70)
    
    # Basic information
    print(f"\nDataset shape: {calories_data.shape}")
    
    print("\nDataset information:")
    print(calories_data.info())
    
    print("\nStatistical summary:")
    print(calories_data.describe())
    
    # Check for missing values
    print("\nMissing values:")
    missing_values = calories_data.isnull().sum()
    print(missing_values)
    
    if missing_values.sum() > 0:
        print(f"\nTotal missing values: {missing_values.sum()}")
    else:
        print("\nNo missing values found!")
    
    # Unique values in categorical columns
    print("\nUnique values in Gender column:")
    print(calories_data['Gender'].value_counts())
    
    return calories_data

def visualize_data(calories_data, save_plots=True):
    """
    Create visualizations for data understanding
    
    Parameters:
    calories_data (DataFrame): Combined dataset
    save_plots (bool): Whether to save plots as images
    """
    print("\n" + "="*70)
    print("Data Visualization")
    print("="*70)
    
    # Create output directory for plots
    if save_plots and not os.path.exists('plots'):
        os.makedirs('plots')
    
    # 1. Gender distribution
    plt.figure(figsize=(10, 6))
    sns.countplot(x='Gender', data=calories_data, palette='Set2')
    plt.title('Gender Distribution', fontsize=16, fontweight='bold')
    plt.xlabel('Gender (0=Male, 1=Female)', fontsize=14)
    plt.ylabel('Count', fontsize=14)
    
    # Add count labels on bars
    for p in plt.gca().patches:
        height = p.get_height()
        plt.gca().text(p.get_x() + p.get_width()/2., height + 5,
                      f'{int(height)}', ha='center', va='bottom')
    
    if save_plots:
        plt.savefig('plots/gender_distribution.png', bbox_inches='tight', dpi=300)
    plt.show()
    
    # 2. Distribution plots for numerical features
    numerical_features = ['Age', 'Height', 'Weight', 'Duration', 'Heart_Rate', 'Body_Temp', 'Calories']
    
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    axes = axes.flatten()
    
    for i, feature in enumerate(numerical_features):
        if i < len(axes):
            sns.histplot(data=calories_data, x=feature, kde=True, ax=axes[i], color='skyblue')
            axes[i].set_title(f'{feature} Distribution', fontsize=12, fontweight='bold')
            axes[i].set_xlabel(feature, fontsize=10)
            axes[i].set_ylabel('Frequency', fontsize=10)
    
    # Remove empty subplots
    for i in range(len(numerical_features), len(axes)):
        fig.delaxes(axes[i])
    
    plt.tight_layout()
    if save_plots:
        plt.savefig('plots/numerical_distributions.png', bbox_inches='tight', dpi=300)
    plt.show()
    
    # 3. Correlation heatmap
    plt.figure(figsize=(12, 10))
    
    # Convert Gender to numerical if it's not already
    if calories_data['Gender'].dtype == 'object':
        calories_data_numeric = calories_data.copy()
        calories_data_numeric['Gender'] = calories_data_numeric['Gender'].map({'male': 0, 'female': 1})
    else:
        calories_data_numeric = calories_data.copy()
    
    correlation = calories_data_numeric.corr()
    
    mask = np.triu(np.ones_like(correlation, dtype=bool))
    sns.heatmap(correlation, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
                center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8})
    plt.title('Feature Correlation Heatmap', fontsize=16, fontweight='bold', pad=20)
    
    if save_plots:
        plt.savefig('plots/correlation_heatmap.png', bbox_inches='tight', dpi=300)
    plt.show()
    
    # 4. Scatter plots: Calories vs key features
    key_features = ['Duration', 'Heart_Rate', 'Body_Temp', 'Weight']
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes = axes.flatten()
    
    for i, feature in enumerate(key_features):
        sns.scatterplot(data=calories_data, x=feature, y='Calories', 
                       hue='Gender', alpha=0.7, ax=axes[i])
        axes[i].set_title(f'Calories vs {feature}', fontsize=12, fontweight='bold')
        axes[i].set_xlabel(feature, fontsize=10)
        axes[i].set_ylabel('Calories', fontsize=10)
        axes[i].legend(title='Gender')
    
    plt.tight_layout()
    if save_plots:
        plt.savefig('plots/calories_vs_features.png', bbox_inches='tight', dpi=300)
    plt.show()

def preprocess_data(calories_data):
    """
    Preprocess the data for model training
    
    Parameters:
    calories_data (DataFrame): Combined dataset
    
    Returns:
    tuple: (X, Y, feature_names)
    """
    print("\n" + "="*70)
    print("Data Preprocessing")
    print("="*70)
    
    # Create a copy to avoid modifying original data
    data = calories_data.copy()
    
    # Check and convert Gender to numerical
    if data['Gender'].dtype == 'object':
        print("Converting Gender to numerical values...")
        data['Gender'] = data['Gender'].map({'male': 0, 'female': 1})
        print("Gender conversion completed: 0=Male, 1=Female")
    
    # Display unique values in Gender
    print(f"\nGender values after conversion: {sorted(data['Gender'].unique())}")
    
    # Separate features and target
    X = data.drop(columns=['User_ID', 'Calories'], axis=1)
    Y = data['Calories']
    feature_names = X.columns.tolist()
    
    print(f"\nFeatures shape: {X.shape}")
    print(f"Target shape: {Y.shape}")
    print(f"\nFeatures: {feature_names}")
    
    print("\nFirst 5 rows of features (X):")
    print(X.head())
    
    print("\nFirst 5 rows of target (Y):")
    print(Y.head())
    
    # Basic statistics of target variable
    print("\nTarget variable (Calories) statistics:")
    print(f"Mean: {Y.mean():.2f}")
    print(f"Std: {Y.std():.2f}")
    print(f"Min: {Y.min():.2f}")
    print(f"Max: {Y.max():.2f}")
    
    return X, Y, feature_names

def train_model(X, Y, feature_names):
    """
    Train XGBoost Regressor model
    
    Parameters:
    X: Features
    Y: Target
    feature_names: List of feature names
    
    Returns:
    tuple: (model, X_train, X_test, Y_train, Y_test, scaler)
    """
    print("\n" + "="*70)
    print("Model Training - XGBoost Regressor")
    print("="*70)
    
    # Split data
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.2, random_state=2
    )
    
    print(f"\nData splitting:")
    print(f"Original data shape: {X.shape}")
    print(f"Training set shape: {X_train.shape}")
    print(f"Testing set shape: {X_test.shape}")
    
    print(f"\nTraining set target statistics:")
    print(f"Mean: {Y_train.mean():.2f}")
    print(f"Std: {Y_train.std():.2f}")
    
    print(f"\nTest set target statistics:")
    print(f"Mean: {Y_test.mean():.2f}")
    print(f"Std: {Y_test.std():.2f}")
    
    # Train XGBoost model
    print("\nTraining XGBoost Regressor...")
    model = XGBRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=5,
        random_state=2
    )
    
    model.fit(X_train, Y_train)
    
    print("Model training completed!")
    print(f"\nModel parameters:")
    print(f"Number of estimators: {model.n_estimators}")
    print(f"Learning rate: {model.learning_rate}")
    print(f"Max depth: {model.max_depth}")
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\nFeature Importance:")
    print(feature_importance.to_string(index=False))
    
    # Plot feature importance
    plt.figure(figsize=(10, 6))
    sns.barplot(data=feature_importance, x='importance', y='feature', palette='viridis')
    plt.title('Feature Importance - XGBoost Regressor', fontsize=16, fontweight='bold')
    plt.xlabel('Importance', fontsize=14)
    plt.ylabel('Feature', fontsize=14)
    plt.tight_layout()
    
    if os.path.exists('plots'):
        plt.savefig('plots/feature_importance.png', bbox_inches='tight', dpi=300)
    plt.show()
    
    return model, X_train, X_test, Y_train, Y_test

def evaluate_model(model, X_train, Y_train, X_test, Y_test):
    """
    Evaluate model performance
    
    Parameters:
    model: Trained model
    X_train, Y_train: Training data
    X_test, Y_test: Testing data
    """
    print("\n" + "="*70)
    print("Model Evaluation")
    print("="*70)
    
    # Predictions
    train_predictions = model.predict(X_train)
    test_predictions = model.predict(X_test)
    
    # Calculate metrics
    train_mae = metrics.mean_absolute_error(Y_train, train_predictions)
    train_mse = metrics.mean_squared_error(Y_train, train_predictions)
    train_rmse = np.sqrt(train_mse)
    train_r2 = metrics.r2_score(Y_train, train_predictions)
    
    test_mae = metrics.mean_absolute_error(Y_test, test_predictions)
    test_mse = metrics.mean_squared_error(Y_test, test_predictions)
    test_rmse = np.sqrt(test_mse)
    test_r2 = metrics.r2_score(Y_test, test_predictions)
    
    print("\nTraining Set Performance:")
    print(f"Mean Absolute Error (MAE): {train_mae:.4f}")
    print(f"Mean Squared Error (MSE): {train_mse:.4f}")
    print(f"Root Mean Squared Error (RMSE): {train_rmse:.4f}")
    print(f"R² Score: {train_r2:.4f}")
    
    print("\nTest Set Performance:")
    print(f"Mean Absolute Error (MAE): {test_mae:.4f}")
    print(f"Mean Squared Error (MSE): {test_mse:.4f}")
    print(f"Root Mean Squared Error (RMSE): {test_rmse:.4f}")
    print(f"R² Score: {test_r2:.4f}")
    
    # Actual vs Predicted plot for test set
    plt.figure(figsize=(12, 10))
    
    # Plot 1: Scatter plot
    plt.subplot(2, 2, 1)
    plt.scatter(Y_test, test_predictions, alpha=0.6, color='blue')
    plt.plot([Y_test.min(), Y_test.max()], [Y_test.min(), Y_test.max()], 
             'r--', lw=2, label='Perfect Prediction')
    plt.xlabel('Actual Calories', fontsize=12)
    plt.ylabel('Predicted Calories', fontsize=12)
    plt.title('Actual vs Predicted Calories', fontsize=14, fontweight='bold')
    plt.legend()
    
    # Plot 2: Residuals
    plt.subplot(2, 2, 2)
    residuals = Y_test - test_predictions
    plt.scatter(test_predictions, residuals, alpha=0.6, color='green')
    plt.axhline(y=0, color='r', linestyle='--', linewidth=2)
    plt.xlabel('Predicted Calories', fontsize=12)
    plt.ylabel('Residuals', fontsize=12)
    plt.title('Residual Plot', fontsize=14, fontweight='bold')
    
    # Plot 3: Distribution of residuals
    plt.subplot(2, 2, 3)
    sns.histplot(residuals, kde=True, color='purple')
    plt.xlabel('Residuals', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title('Residual Distribution', fontsize=14, fontweight='bold')
    
    # Plot 4: Error distribution
    plt.subplot(2, 2, 4)
    error_percentage = (residuals / Y_test) * 100
    sns.histplot(error_percentage, kde=True, color='orange')
    plt.xlabel('Error Percentage (%)', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title('Error Percentage Distribution', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    if os.path.exists('plots'):
        plt.savefig('plots/model_evaluation.png', bbox_inches='tight', dpi=300)
    plt.show()
    
    # Display sample predictions
    print("\n" + "="*50)
    print("Sample Predictions (First 10 test samples)")
    print("="*50)
    
    sample_results = pd.DataFrame({
        'Actual': Y_test.values[:10],
        'Predicted': test_predictions[:10],
        'Absolute Error': np.abs(Y_test.values[:10] - test_predictions[:10]),
        'Error %': (np.abs(Y_test.values[:10] - test_predictions[:10]) / Y_test.values[:10]) * 100
    })
    
    print(sample_results.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    
    return test_predictions, test_mae

def save_model_and_features(model, feature_names, model_path='calories_model.pkl'):
    """
    Save trained model and feature names
    
    Parameters:
    model: Trained model
    feature_names: List of feature names
    model_path: Path to save model
    """
    # Save model
    with open(model_path, 'wb') as file:
        pickle.dump(model, file)
    print(f"\nModel saved as '{model_path}'")
    
    # Save feature names
    features_path = 'feature_names.pkl'
    with open(features_path, 'wb') as file:
        pickle.dump(feature_names, file)
    print(f"Feature names saved as '{features_path}'")

def main():
    """Main execution function"""
    print("="*70)
    print("Calories Burnt Prediction - Complete Pipeline")
    print("="*70)
    
    # Create directories if they don't exist
    if not os.path.exists('data'):
        os.makedirs('data')
        print("Created 'data' directory")
        print("Please download the datasets and place them in the 'data' folder:")
        print("- calories.csv")
        print("- exercise.csv")
        return
    
    # Load and combine data
    calories_data = load_and_combine_data('data/calories.csv', 'data/exercise.csv')
    
    if calories_data is None:
        return
    
    # Explore data
    explore_data(calories_data)
    
    # Visualize data
    visualize_data(calories_data, save_plots=True)
    
    # Preprocess data
    X, Y, feature_names = preprocess_data(calories_data)
    
    # Train model
    model, X_train, X_test, Y_train, Y_test = train_model(X, Y, feature_names)
    
    # Evaluate model
    test_predictions, test_mae = evaluate_model(model, X_train, Y_train, X_test, Y_test)
    
    # Save model and features
    save_model_and_features(model, feature_names)
    
    print("\n" + "="*70)
    print("Training Pipeline Completed Successfully!")
    print("="*70)
    print(f"\nFinal Model Performance:")
    print(f"Test MAE: {test_mae:.4f} calories")
    print(f"Model ready for predictions!")
    print(f"\nRun 'python calories_prediction.py' to make predictions")
    print("="*70)

if __name__ == "__main__":
    main()