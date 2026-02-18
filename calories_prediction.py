import numpy as np
import pandas as pd
import pickle
import sys
import matplotlib.pyplot as plt
import seaborn as sns

# Set plot style
sns.set(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

def load_model_and_features(model_path='calories_model.pkl', features_path='feature_names.pkl'):
    """
    Load trained model and feature names
    
    Parameters:
    model_path (str): Path to saved model
    features_path (str): Path to feature names
    
    Returns:
    tuple: (model, feature_names) or (None, None) if error
    """
    try:
        with open(model_path, 'rb') as file:
            model = pickle.load(file)
        print(f"✓ Model loaded successfully from '{model_path}'")
        
        with open(features_path, 'rb') as file:
            feature_names = pickle.load(file)
        print(f"✓ Feature names loaded successfully from '{features_path}'")
        
        return model, feature_names
        
    except FileNotFoundError as e:
        print(f"✗ Error: {e}")
        print("\nPlease run 'python train_calories_model.py' first to train and save the model.")
        return None, None

def predict_calories(model, input_data, feature_names=None):
    """
    Predict calories burnt
    
    Parameters:
    model: Trained model
    input_data: List or array of features
    feature_names: List of feature names for display
    
    Returns:
    float: Predicted calories
    """
    # Convert to numpy array
    input_array = np.asarray(input_data)
    
    # Reshape for single prediction
    input_reshaped = input_array.reshape(1, -1)
    
    # Make prediction
    prediction = model.predict(input_reshaped)[0]
    
    # Display input details if feature names are available
    if feature_names and len(feature_names) == len(input_data):
        print("\n" + "="*50)
        print("INPUT FEATURES")
        print("="*50)
        for i, (name, value) in enumerate(zip(feature_names, input_data)):
            print(f"{i+1:2}. {name:15}: {value}")
        print("="*50)
    
    return prediction

def display_prediction_result(prediction, input_data=None):
    """
    Display prediction result
    
    Parameters:
    prediction (float): Predicted calories
    input_data: Original input data for context
    """
    print("\n" + "="*50)
    print("PREDICTION RESULT")
    print("="*50)
    print(f"🔥 Predicted Calories Burnt: {prediction:.2f}")
    
    # Provide interpretation
    if prediction < 100:
        intensity = "Light activity"
    elif prediction < 300:
        intensity = "Moderate activity"
    elif prediction < 500:
        intensity = "Vigorous activity"
    else:
        intensity = "Very intense activity"
    
    print(f"🏃 Activity Intensity: {intensity}")
    
    # Compare with average if we have duration
    if input_data and len(input_data) > 4:  # Assuming duration is at index 4
        duration = input_data[4]
        if duration > 0:
            calories_per_minute = prediction / duration
            print(f"⏱️  Calories per minute: {calories_per_minute:.2f}")
            
            # Typical ranges
            if calories_per_minute < 5:
                comparison = "Light walking"
            elif calories_per_minute < 10:
                comparison = "Brisk walking or light cycling"
            elif calories_per_minute < 15:
                comparison = "Running or swimming"
            else:
                comparison = "High-intensity training"
            
            print(f"📊 Typical activity: {comparison}")
    
    print("="*50)

def get_sample_data(sample_type='moderate'):
    """
    Get sample input data based on activity type
    
    Parameters:
    sample_type (str): Type of sample ('light', 'moderate', 'vigorous')
    
    Returns:
    list: Sample input data
    """
    samples = {
        'light': {
            'description': 'Light walking activity',
            'data': [0, 30, 170.0, 65.0, 30.0, 90.0, 37.0]  # Male, 30yo, 30min light
        },
        'moderate': {
            'description': 'Moderate running activity',
            'data': [0, 25, 175.0, 70.0, 45.0, 130.0, 38.0]  # Male, 25yo, 45min moderate
        },
        'vigorous': {
            'description': 'Vigorous HIIT workout',
            'data': [1, 28, 165.0, 60.0, 60.0, 160.0, 38.8]  # Female, 28yo, 60min intense
        }
    }
    
    if sample_type in samples:
        print(f"\nUsing {samples[sample_type]['description']} sample")
        return samples[sample_type]['data']
    else:
        # Default moderate sample
        return [0, 25, 175.0, 70.0, 30.0, 120.0, 38.5]

def interactive_mode():
    """
    Interactive mode for user input
    """
    print("\n" + "="*60)
    print("Interactive Calories Prediction")
    print("="*60)
    
    model, feature_names = load_model_and_features()
    if model is None:
        return
    
    print("\nPlease enter the following information:")
    print("Note: Gender - 0 for Male, 1 for Female")
    
    prompts = [
        "Gender (0=Male, 1=Female): ",
        "Age (years): ",
        "Height (cm): ",
        "Weight (kg): ",
        "Exercise Duration (minutes): ",
        "Heart Rate (bpm): ",
        "Body Temperature (°C): "
    ]
    
    input_data = []
    
    for i, prompt in enumerate(prompts):
        while True:
            try:
                value = float(input(prompt))
                
                # Basic validation
                if i == 0:  # Gender
                    if value not in [0, 1]:
                        print("Gender must be 0 (Male) or 1 (Female)")
                        continue
                elif i == 1:  # Age
                    if value < 10 or value > 100:
                        print("Please enter a valid age (10-100)")
                        continue
                elif i == 2:  # Height
                    if value < 100 or value > 250:
                        print("Please enter a valid height (100-250 cm)")
                        continue
                elif i == 3:  # Weight
                    if value < 30 or value > 200:
                        print("Please enter a valid weight (30-200 kg)")
                        continue
                elif i == 4:  # Duration
                    if value < 1 or value > 300:
                        print("Please enter a valid duration (1-300 minutes)")
                        continue
                elif i == 5:  # Heart Rate
                    if value < 40 or value > 220:
                        print("Please enter a valid heart rate (40-220 bpm)")
                        continue
                elif i == 6:  # Body Temperature
                    if value < 35 or value > 42:
                        print("Please enter a valid body temperature (35-42 °C)")
                        continue
                
                input_data.append(value)
                break
                
            except ValueError:
                print("Please enter a valid number")
    
    # Make prediction
    prediction = predict_calories(model, input_data, feature_names)
    
    # Display result
    display_prediction_result(prediction, input_data)

def batch_prediction_mode():
    """
    Batch prediction mode for multiple inputs
    """
    print("\n" + "="*60)
    print("Batch Prediction Mode")
    print("="*60)
    
    model, feature_names = load_model_and_features()
    if model is None:
        return
    
    print("\nEnter multiple data points (one per line, comma-separated)")
    print("Format: Gender,Age,Height,Weight,Duration,Heart_Rate,Body_Temp")
    print("Gender: 0=Male, 1=Female")
    print("Enter 'done' when finished")
    
    inputs = []
    line_num = 1
    
    while True:
        line = input(f"\nData point {line_num} (or 'done'): ").strip()
        
        if line.lower() == 'done':
            break
        
        try:
            values = [float(x.strip()) for x in line.split(',')]
            if len(values) != 7:
                print(f"Error: Expected 7 values, got {len(values)}")
                continue
            
            inputs.append(values)
            line_num += 1
        except ValueError:
            print("Error: Please enter valid numbers separated by commas")
    
    if not inputs:
        print("No data provided. Exiting batch mode.")
        return
    
    print(f"\nProcessing {len(inputs)} data points...")
    
    # Convert to numpy array
    inputs_array = np.array(inputs)
    
    # Make predictions
    predictions = model.predict(inputs_array)
    
    # Create results DataFrame
    results = []
    for i, (input_row, prediction) in enumerate(zip(inputs, predictions)):
        result = {
            'ID': i + 1,
            'Calories_Predicted': prediction,
            'Gender': 'Male' if input_row[0] == 0 else 'Female',
            'Age': input_row[1],
            'Height': input_row[2],
            'Weight': input_row[3],
            'Duration': input_row[4],
            'Heart_Rate': input_row[5],
            'Body_Temp': input_row[6]
        }
        results.append(result)
    
    # Convert to DataFrame
    df_results = pd.DataFrame(results)
    
    # Display results
    print("\n" + "="*70)
    print("BATCH PREDICTION RESULTS")
    print("="*70)
    
    print(df_results[['ID', 'Calories_Predicted', 'Gender', 'Age', 'Duration']].to_string(index=False))
    
    # Summary statistics
    print("\n" + "="*40)
    print("SUMMARY STATISTICS")
    print("="*40)
    print(f"Total predictions: {len(predictions)}")
    print(f"Average calories: {np.mean(predictions):.2f}")
    print(f"Minimum calories: {np.min(predictions):.2f}")
    print(f"Maximum calories: {np.max(predictions):.2f}")
    print(f"Standard deviation: {np.std(predictions):.2f}")
    
    # Save to CSV
    output_file = 'batch_predictions.csv'
    df_results.to_csv(output_file, index=False)
    print(f"\nResults saved to '{output_file}'")

def main():
    """Main execution function"""
    print("="*70)
    print("Calories Burnt Prediction System")
    print("="*70)
    
    # Load model and features
    model, feature_names = load_model_and_features()
    if model is None:
        sys.exit(1)
    
    # Use a sample input
    print("\nUsing sample data for prediction...")
    input_data = get_sample_data('moderate')
    
    # Make prediction
    prediction = predict_calories(model, input_data, feature_names)
    
    # Display result
    display_prediction_result(prediction, input_data)
    
    # Additional sample predictions
    print("\n" + "="*70)
    print("Additional Sample Predictions")
    print("="*70)
    
    sample_types = ['light', 'moderate', 'vigorous']
    
    for sample_type in sample_types:
        sample_data = get_sample_data(sample_type)
        sample_prediction = predict_calories(model, sample_data, None)
        print(f"\n{sample_type.title()} Activity:")
        print(f"  Predicted Calories: {sample_prediction:.2f}")

if __name__ == "__main__":
    main()
    
    # Offer interactive modes
    print("\n" + "="*70)
    print("Select Mode:")
    print("1. Interactive prediction (enter your own data)")
    print("2. Batch prediction (multiple inputs)")
    print("3. Exit")
    
    choice = input("\nEnter choice (1-3): ").strip()
    
    if choice == '1':
        interactive_mode()
    elif choice == '2':
        batch_prediction_mode()
    elif choice == '3':
        print("Exiting...")
    else:
        print("Invalid choice. Exiting...")