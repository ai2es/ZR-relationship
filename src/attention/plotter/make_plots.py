# File: src/attention/plotter/make_plots.py
# -*- coding: utf-8 -*-
"""
Created on Thu Jul 31 10:00:00 2025
"""
import matplotlib.pyplot as plt
import test
import numpy as np 
import pandas as pd
import os 
import tensorflow as tf 
import keras 
import glob 

# Add the src/attention path to sys.path if needed 
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))  # Add src/attention to sys.path in a portable way
from model_verify import *
from radar_base import load_dataset, create_args

if __name__ == "__main__":
    #Create plots for the attention model    
    # ---------------------------------- CONFIGURATION ----------------------------------
    model_path = '/scratch/vishnupk/models/615_Mesoformer_loss_rmsew1_lr_1e6__615.keras'  # Replace with the actual path to your model
    data_path = '/home/vishnupk/ai2es/vishnupk/mesoformer/radar/'
    # -----------------------------------------------------------------------------------
    # Create the command line arguments
    args = create_args()  # Create the command line arguments 
    args.model_path = model_path  # Set the model path in args
    args.dataset_path = data_path  # Set the data path in args
    
    # Load the dataset 
    dataset, val_dataset, test_dataset = load_dataset(args)
    dataset = dataset.batch(64)  # Batch the training dataset
    val_dataset = val_dataset.batch(64)  # Batch the validation dataset
    # test_dataset = test_dataset.take(100)  # Take the first 1000 samples for testing
    test_dataset = test_dataset.batch(64)  # Batch the test dataset

    # dataset = tf.data.Dataset.load(data_path)  # Load the training dataset
    # test_dataset = dataset.take(1000)  # Take the first 64 samples for testing
    # test_dataset = dataset.batch(32)  # Batch the test dataset
    print('Creating plots for the attention model...')  # Print a message to indicate the plots are being created 

    # Shuffle and batch the training dataset 
    # train_dataset = dataset.repeat().shuffle(buffer_size=100).batch(args.batch_size)  # Shuffle and batch the training dataset
    # val_dataset = val_dataset.shuffle(buffer_size=100).batch(args.batch_size)  # Batch the validation dataset
    # test_dataset = test_dataset.batch(args.batch_size)

    # Step 1: Load the model 
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at {model_path}")
    model = keras.models.load_model(model_path)
    print(f"Model loaded from {model_path}") 
    # Load the dataset 

    # Step 2: Make predictions on the test dataset 
    predictions = model.predict(test_dataset, verbose=1)
    print("Predictions made on the test dataset")

    print(predictions[0].shape)
  
    
    # Step 3: Stack the predictions (Dont convert to a numpy array)
    predictions = np.stack(predictions, axis=1)
    # Squeeze Predictions to remove any singleton dimensions 
    predictions = np.squeeze(predictions)  # Remove any singleton dimensions from the predictions 
    predictions_df = pd.DataFrame(predictions, columns=['Model Estimation', 'Classifier', 'Model Raw Estimation'])   # Create a DataFrame from the predictions, assuming predictions is a 2D array with 3 columns
    
    # Add a column for actual values from test_dataset 
    actual_values = []  # Initialize a list to store actual values
    actual_class = []  # Initialize a list to store actual classes 
    for batch in test_dataset:
        actual_values.extend(batch[1][0].numpy())  # Assuming 'label' is the key for actual values in the dataset
        actual_class.extend(batch[1][1].numpy())  # Assuming 'class' is the key for actual classes in the dataset
    predictions_df['Actual Values'] = actual_values[:len(predictions_df)]  # Add actual values to the DataFrame, ensuring the length matches predictions
    predictions_df['Actual Class'] = actual_class[:len(predictions_df)]  # Add actual classes to the DataFrame, ensuring the length matches predictions 
    print("Predictions DataFrame created with actual values")  # Print a message to indicate the DataFrame is created 
    # Save the predictions DataFrame to a CSV file 
    predictions_df.to_csv('predictions_new.csv', index=False)  # Save the predictions DataFrame to a CSV file 

    # Make line plots for the predictions 
    plt.figure(figsize=(12, 6))  # Create a figure for the plot
    plt.plot(predictions_df['Actual Values'], label='Actual Values', color='orange')  # Plot the actual values 
    plt.plot(predictions_df['Model Estimation'], label='Model Estimation', color='green')  # Plot the model estimation
    plt.plot(predictions_df['Model Raw Estimation'], label='Model Raw Estimation', color='purple')  # Plot the model raw estimation
    plt.title('Estimations from the Mesoformer Model')  # Set the title of the plot
    plt.xlabel('Sample Index')  # Set the x-axis label
    plt.ylabel('Estimated Value')  # Set the y-axis label
    plt.legend()  # Show the legend
    plt.grid(True)  # Add a grid to the plot
    plt.savefig('predictions_plot.png')  # Save the plot as an image file
    plt.show()  # Display the plot
    print("Predictions plot saved as 'predictions_plot.png'")  # Print a message to indicate the plot is saved 

    # Make Scatter plots for the predictions 
    plt.figure(figsize=(12, 6))  # Create a figure for the scatter plot
    plt.scatter(predictions_df['Actual Values'], predictions_df['Model Estimation'], label='Model Estimation', color='green', alpha=0.5)  # Scatter plot for model estimation
    plt.scatter(predictions_df['Actual Values'], predictions_df['Model Raw Estimation'], label='Model Raw Estimation', color='purple', alpha=0.5)  # Scatter plot for model raw estimation
    # Draw XY line for reference 
    max_value = max(predictions_df['Actual Values'].max(), predictions_df['Model Estimation'].max(), predictions_df['Model Raw Estimation'].max())  # Get the maximum value for the x and y axes 
    plt.plot([0, max_value], [0, max_value], linestyle='--', label='y=x')  # Draw a dashed line for y=x reference
    plt.title('Scatter Plot of Predictions from the Mesoformer Model')  # Set the title of the scatter plot
    plt.xlabel('Actual Values')  # Set the x-axis label
    plt.ylabel('Estimated Value')  # Set the y-axis label
    plt.legend()  # Show the legend
    plt.grid(True)  # Add a grid to the scatter plot
    plt.savefig('predictions_scatter_plot.png')  # Save the scatter plot as an image file
    plt.show()  # Display the scatter plot
    print("Predictions scatter plot saved as 'predictions_scatter_plot.png'")  # Print a message to indicate the scatter plot is saved

    
    


