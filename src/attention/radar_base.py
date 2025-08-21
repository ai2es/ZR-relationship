from ast import Store, mod
from math import log

import test
import tensorflow as tf 
from model_verify import *
import os
import re 
import numpy as np 
import pandas as pd 
import xarray as xr 
import argparse 
import wandb 
import glob 
import time
from wandb.integration.keras import WandbMetricsLogger, WandbModelCheckpoint
import datetime
import keras 
os.environ['KERAS_BACKEND'] = 'tensorflow'
from keras_hub.layers import TransformerEncoder, TransformerDecoder
from Encoding import LatLonEmbedding 
import matplotlib.pyplot as plt 
from dataset_loader import DatasetLoaderV3 as DatasetLoader   
from tensorflow.keras.callbacks import ReduceLROnPlateau

from utils import get_next_experiment_number
import warnings
# tf.debugging.set_log_device_placement(True) # Enable device placement logging for debugging purposes (running on CPU or GPU)
# tf.config.optimizer.set_jit(True)  # Enable XLA (Accelerated Linear Algebra) for performance optimization
# os.environ['TF_CPP_MIN_LOG_LEVEL'] = '0'  # Show all logs

# warnings.filterwarnings("ignore", category=RuntimeWarning)

# ---------------- Functions for command line arguments -------------- 

def list_of_strings(arg):
    '''
    This function converts a string of comma separated values into a list of strings. 
    It is used to parse the command line arguments. 
    '''
    return arg.split(',')

def list_of_ints(arg):
    '''
    This function converts a string of comma separated values into a list of integers. 
    It is used to parse the command line arguments. 
    '''
    return [int(x) for x in arg.split(',')]

def list_of_floats(arg):
    '''
    This function converts a string of comma separated values into a list of floats. 
    It is used to parse the command line arguments. 
    '''
    return [float(x) for x in arg.split(',')]

def create_args():
    """
    Function to return the args for the model.
    """
    parser = argparse.ArgumentParser(description='Train a Transformer model on mesonet, radiometer and radar dataset.', fromfile_prefix_chars='@') 
    
    # -------------- Dataset Paths --------------  

    # We will only use the created TF_dataset. A lot of preprocessing is done in the create_radar_tf_dataset.py script. 
    parser.add_argument("--dataset_path", type=str, default="/home/vishnupk/ai2es/vishnupk/mesoformer/radar/three_stations/", help="Path to the radar dataset directory")
    parser.add_argument("--cache_dir", type=str, default=None, help="Path to the cache directory")
    parser.add_argument("--filter_zero", action='store_true', help="Filters out zero values from the dataset.")
    # -------------- Model Parameters -------------- 

    parser.add_argument('--d_model', type=int, default=512, help='Dimension of the model')
    parser.add_argument('--num_layers', type=int, default=2, help='Number of layers in the model')
    parser.add_argument('--num_heads', type=int, default=8, help='Number of heads in the model')
    parser.add_argument('--patch_size_lat', type=int, default=16, help='Number of latitude points in each patch')
    parser.add_argument('--patch_size_lon', type=int, default=16, help='Number of longitude points in each patch')
    parser.add_argument('--start_lat', type=float, default=40.47658, help='Starting latitude for the patches')
    parser.add_argument('--start_lon', type=float, default=-79.76259, help='Starting longitude for the patches')
    parser.add_argument('--lat_spacing', type=float, default=0.01, help='Spacing between latitude points')
    parser.add_argument('--lon_spacing', type=float, default=0.01, help='Spacing between longitude points')
    parser.add_argument('--dff', type=int, default=512, help='Dimension of the feed-forward network')
    parser.add_argument('--embed_dim', type=int, default=64, help='Dimension of the embedding layer')
    parser.add_argument('--num_radiometer_layers', type=int, default=7, help='Number of radiometer layers')
    parser.add_argument('--radiometer_filters', type=list_of_ints, default='8,8,16,16,32,64,128', help='Number of filters in the radiometer layers')
    parser.add_argument('--num_radar_layers', type=int, default=5, help='Number of radar layers')
    parser.add_argument('--radar_filters', type=list_of_ints, default='8,16,32,64,128', help='Number of filters in the radar layers')
    parser.add_argument('--num_dense_layers', type=int, default=3, help='Number of dense layers')
    parser.add_argument('--dense_units', type=list_of_ints, default='128,64,32', help='Number of units in the dense layers')

    # --------------- Experiment Parameters -------------- 
    parser.add_argument('--nogo', action='store_true', help='Disable Experiment')
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='Learning rate for the model')
    parser.add_argument('--loss_weights', type=list_of_floats, default='1.0,1.0,1.0', help='Loss weights for the model')
    # Since it is a combination problem we want to set the metrics by default to 'mae' and 'binary_accuracy' 
    parser.add_argument('--loss', type=list_of_strings, default='mse,binary_crossentropy,mse', help='Loss functions to use for the model')
    parser.add_argument('--metrics', type=list_of_strings, default='root_mean_squared_error,binary_accuracy,root_mean_squared_error', help='Metrics to use for the model')
    # parser.add_argument('--metrics', type=list_of_strings, default='rmse', help='Metrics to use for the model')
    parser.add_argument('--optimizer', type=str, default='adam', help='Optimizer to use for the model')
    parser.add_argument('--steps_per_epoch', type=int, default=100, help='Steps per epoch for training') 
    parser.add_argument('--patience', type=int, default=20, help='Patience for early stopping')
    parser.add_argument('--epochs', type=int, default=1000, help='Number of epochs to train the model')
    parser.add_argument('--batch_size', type=int, default=512, help='Batch size for training')
    parser.add_argument('--validation_split', type=float, default=0.2, help='Validation split for the model')
    parser.add_argument('--testing_split', type=float, default=0.2, help='Testing split for the model') 
    parser.add_argument('--validation_steps', type=int, default=100, help='Number of validation steps per epoch') 
    parser.add_argument('--clipnorm', type=float, default=0.0001, help='Clipnorm for the optimizer') 
    parser.add_argument('--l1', type=float, default=None, help='L1 regularization factor for the model')
    parser.add_argument('--l2', type=float, default=None, help='L2 regularization factor for the model')
    parser.add_argument('--Dropout_rate', type=float, default=0.1, help='Dropout rate for the model') 
    parser.add_argument('--attention_dropout', type=float, default=0.1, help='Dropout rate for the attention layers')
    parser.add_argument('--spatial_dropout', type=float, default=0.1, help='Spatial dropout rate for the model')  # Spatial dropout rate for the model
    # --------------- WandB Parameters --------------
    parser.add_argument('--use_wandb', action='store_true', help='Use Weight and Biases for logging')
    parser.add_argument('--wandb_project', type=str, default='Mesoformer', help='WandB project name')
    parser.add_argument('--wandb_entity', type=str, default='vishnupk', help='WandB entity name')
    
    # --------------- Model Load/Save --------------
    parser.add_argument('--save_model', action='store_true', help='Save the model after training')
    parser.add_argument('--model_path', type=str, default='/scratch/vishnupk/models/', help='Path to save the model')
    parser.add_argument('--model_name', type=str, default='Mesoformer', help='Name of the model to save')

    # --------------- Experiment Control -------------- 
    parser.add_argument('--experiment_number', type=int, default=0, help='Experiment number for logging')
    parser.add_argument('--exp_name', type=list_of_strings, default='radar,steps50', help='Name the experiment with changes and they will get added to the model name in wandb')

    args = parser.parse_args()
    
    return args


# ---------------- Data Loading ----------------

def load_dataset(args):
    """
    Function to load the dataset from the specified path. 

    I want to cache after performing the deterministic actions like filtering and mapping. 
    """
    print(args.dataset_path)

    # list all the folders in the dataset path 
    folders = sorted(glob.glob(os.path.join(args.dataset_path, '*')))  # Get all the folders in the directory 
    print(folders)
    
    # search in subfolders for files as the dataset might be stored in subfolders 
    files = []
    for folder in folders:
        files.extend(glob.glob(os.path.join(folder, '*_tfdataset')))  # Get all the tfdataset files in each subfolder
    files = sorted(files)
    print(files)
    if not files:
        raise FileNotFoundError(f"No dataset files found in {args.dataset_path}. Please check the path and ensure the dataset is created.")

    # if files are found, print the number of files found and load them as a tf.data.Dataset 
    print(f"Found {len(files)} dataset files in {args.dataset_path}.")
    # Load the dataset files into a tf.data.Dataset

    # print(files) # Print the files found for debugging purposes
    # split files into train, validation and test sets
    train_split = int(len(files) * (1 - args.validation_split - args.testing_split))  # Calculate the number of training files
    val_split = int(len(files) * args.validation_split)  # Calculate the number of validation files
    test_split = int(len(files) * args.testing_split)  # Calculate the number of test files

    train_files = files[:train_split]  # Get the training files 
    val_files = files[train_split:train_split + val_split]  # Get the validation files
    test_files = files[train_split + val_split:]  # Get the test files 

    # Load all dataset files into a single tf.data.Dataset
    datasets = []
    train_datasets = []
    validation_datasets = [] 
    test_datasets = [] 

    for i, file in enumerate(files):
        
        # temp_data = tf.data.Dataset.load(file).cache(cache_name)  # Load the dataset file and cache it if cache_dir is provided


        temp_data = tf.data.Dataset.load(file)  # Load the dataset file without caching
        
        # Apply filtering and mapping functions to the dataset 

        temp_data = temp_data.filter(filter_by_shape)  # Filter the dataset to keep only the samples with the expected shapes
        temp_data = temp_data.filter(filter_finite)  # Filter the dataset to keep only the samples with finite values
        if args.filter_zero:
            print("Filtering out zero values from the dataset...")
            temp_data = temp_data.filter(filter_nonzero_y)  # Filter the dataset to keep only the samples with non-zero target variables
        temp_data = temp_data.map(add_additional_output)  # Add additional output to the dataset
        temp_data = temp_data.map(add_weights)  # Add weights to the dataset


        if args.cache_dir is not None:
            if args.cache_dir=='RAM':
                # If cache_dir is 'RAM', load the dataset file into memory
                temp_data.cache()  # Cache the dataset in memory
            else:
                cache_name = args.cache_dir + '/' + f"dataset_{i}_{int(time.time())}"
                print(cache_name)
                temp_data.cache(cache_name)
        else:
            # If no cache_dir is provided, load the dataset file without caching
            temp_data = tf.data.Dataset.load(file)

        if file in train_files: 
            train_datasets.append(temp_data)
        elif file in val_files:
            validation_datasets.append(temp_data)
        elif file in test_files:
            test_datasets.append(temp_data)

        # temp_data = tf.data.Dataset.load(file)
        # datasets.append(temp_data)  # Append the loaded dataset to the list of datasets
        # if 'dataset' not in locals():
        #     dataset = temp_data 
        # else:
        #     dataset = dataset.concatenate(temp_data) 


    # # sample from datasets instead 
    train_dataset = tf.data.Dataset.sample_from_datasets(train_datasets)  # Sample from the datasets with equal weights 
    validation_dataset = tf.data.Dataset.sample_from_datasets(validation_datasets)
    test_dataset = tf.data.Dataset.sample_from_datasets(test_datasets)



    # if args.filter_zero:
    #     print("Filtering out zero values from the dataset...")
    #     train_dataset = train_dataset.filter(filter_nonzero_y)  # Filter the dataset to keep only the samples with non-zero target variables 
    #     validation_dataset = validation_dataset.filter(filter_nonzero_y)
    #     test_dataset = test_dataset.filter(filter_nonzero_y)


    print("Successfully Loaded dataset")  # Print the number of samples in the dataset

    return train_dataset, validation_dataset, test_dataset  # Return the loaded datasets


# ---------------- Wandb Initialization ----------------

def build_run_name(args): 
    '''
    This function builds the run name for the experiment. 
    The run name is used to identify the experiment in Weights and Biases. 
    It uses the experiment number, model name, start time and end time to build the run name.
   '''
    # Check if the experiment number file exists, if not create it 
    experiment_number = get_next_experiment_number('experiment_number.txt') 
    run_name = ""    
    run_name += f"{experiment_number}_Mesoformer_"  # Add the experiment number and model name to the run name
    run_name = run_name.replace(':', '_')

    # Add the experiment name to the run name
    if args.exp_name:
        exp_name = '_'.join(args.exp_name)
        run_name += f"{exp_name}_"
    else:
        run_name += "default_"  
    
    # if args.save_model:
    #     # create an empty directory for the model if it does not exist
    #     model_dir = os.path.join(args.model_path, args.model_name, str(experiment_number))
    #     os.makedirs(model_dir, exist_ok=True)
    #     print(f"Model directory created at {model_dir}")  # Print the model directory path
    #     # Save the model to the created directory
    #     args.model_path = model_dir

    args.experiment_number = experiment_number   
    args.model_name = run_name

    return run_name, args

def build_run_tags(args): 
    '''
    This function builds the tags for the run. 
    The tags are used to identify the experiment in Weights and Biases. 
    '''
    tag_list = []
    
    # Add tags based on the arguments
    if args.data_dir:
        tag_list.append(args.data_dir.split('/')[-1])
        
    return tag_list 

# ---------------- Model load/save check ----------------

def save_load_check(model): 

    print('Testing model save and load functionality ...')
    model.save(f'{args.model_name}.keras')

    print('Loading the model...')
    model = keras.models.load_model(f'{args.model_name}.keras')
    
    print('Save Load check complete ...')

    return model 


# ---------------- Dataset Filtering Functions ---------------- 
def filter_nonzero_y(inputs,y):
    '''
    This function filters the data to remove the rows where the target variable is zero.
    It is used to remove the rows where the target variable is zero. 
    '''
    return tf.not_equal(y[1], 0) 

def filter_zero_y(inputs,y):
    '''
    This function filters the data to keep only the rows where the target variable is zero.
    It is used to keep only the rows where the target variable is zero. 
    '''
    return tf.equal(y[1], 0)

# Define a filter function to keep only finite values
def filter_finite(inputs, y):
    # Check if all elements in inputs and y are finite
    all_finite = [tf.reduce_all(tf.math.is_finite(v)) for v in inputs.values()]
    if isinstance(y, (tuple, list)):
        all_finite += [tf.reduce_all(tf.math.is_finite(label)) for label in y if label.dtype.is_floating]
    elif y.dtype.is_floating:
        all_finite.append(tf.reduce_all(tf.math.is_finite(y)))
    return tf.reduce_all(all_finite)

def filter_by_shape(inputs, y):
    expected_shapes = {
        'radar_input': (454, 798, 1),  
        'decoder_input': (1, 2),
        'encoder_no_range': (10, 55),
        'encoder_range': (10, 173, 13), 
        # ...
    }
    checks = []
    for k, expected_shape in expected_shapes.items():
        if k in inputs:
            checks.append(tf.reduce_all(tf.equal(tf.shape(inputs[k]), expected_shape)))
        else:
            checks.append(False)  # If key missing, fail the check
    return tf.reduce_all(checks)

def add_weights(inputs, y):

    """ Function to add weights to the dataset based on the target variable.
    It adds a weight of 1.0 for non-zero target variables and 0.1 for zero target variables.
    """
    y1_float = tf.cast(y[1], tf.float32)
    weights = tf.where(tf.equal(y1_float, 0.0), tf.constant(0.1, dtype=tf.float32), y[0]/10)
    
    # Where weights are greater than 1 set it to 2 -> this is to set high weights to the heavy rainfall cases. 
    # forcing the model to learn more about these cases
    weights = tf.where(weights > 1, 2.0, weights)

    return inputs, y, weights

def add_additional_output(inputs, y):

    """
    Function to add additional output to the dataset.
    It adds a copy of the target variable to the inputs.
    """
    # Add a copy of the regression variable to the outputs 

    # Repeat the regression variable to match the shape of model outputs
    y1, y2 = y
    y3 = y1  # Copy the regression variable
    # y3 = tf.math.log(y1 + 1e-8)  # Log output
    return inputs, (y1, y2, y3)

# Replace the dataset values inf, -inf, nan with 0
def replace_inf_nan(inputs, y):
    """
    Function to replace inf, -inf, nan values in the dataset with 0.
    """
    inputs = {k: tf.where(tf.math.is_finite(v), v, tf.zeros_like(v)) for k, v in inputs.items()}

    return inputs, y  # Return the modified inputs and labels

def pick_station(inputs): 

    return None

# --------------- Experiment -----------

def check_loss_keras_readable(loss_list):
    knownlosses = ['mean_squared_error',  'mse', 'mean_absolute_error', 'mae', 'mean_absolute_percentage_error',
                    'mape', 'mean_squared_logarithmic_error', 'msle', 'cosine_similarity', 'huber', 'log_cosh',
                    'binary_crossentropy', 'categorical_crossentropy', 'sparse_categorical_crossentropy', 'hinge',
                    'squared_hinge', 'categorical_hinge', 'kullback_leibler_divergence', 'poisson', 'cosine_similarity']
    readable_losses = []
    for loss in loss_list:
        if loss in knownlosses:
            readable_losses.append(loss)
        else:
            raise ValueError(f"Unknown loss function: {loss}. Please use one of the known losses: {knownlosses}")
    return readable_losses

def check_metrics_keras_readable(metrics_list):
    knownmetrics = ['accuracy', 'binary_accuracy', 'categorical_accuracy', 'sparse_categorical_accuracy', 'top_k_categorical_accuracy',
                    'mean_squared_error', 'root_mean_squared_error', 'mean_absolute_error', 'mean_absolute_percentage_error',
                    'cosine_similarity', 'binary_crossentropy', 'categorical_crossentropy', 'sparse_categorical_crossentropy', 'kl_divergence']
    readable_metrics = []
    for metric in metrics_list:
        if metric in knownmetrics:

            readable_metrics.append(metric)
        else:
            raise ValueError(f"Unknown metric function: {metric}. Please use one of the known metrics: {knownmetrics}. "
                             f"If you think it is a valid metric please add it to the list as it is still in beta version.")
    return readable_metrics

# ---------------- Plots ----------------

def make_prediction_plot(predictions_df, name='predictions_plot'):
    """
    Function to create a plot of the predictions.
    """
    print(f'Making prediction plot for {name}...')  # Print a message to indicate the prediction plot is being made

    # Make line plots for the predictions 
    plt.figure(figsize=(12, 6))  # Create a figure for the plot
    plt.plot(predictions_df['Actual Values'], label='Actual Values', color='orange')  # Plot the actual values 
    plt.plot(predictions_df['Model Estimation'], label='Model Estimation', color='green')  # Plot the model estimation
    plt.plot(predictions_df['Model Raw Estimation'], label='Model Raw Estimation', color='purple')  # Plot the model raw estimation
    plt.title(f'Estimations over Time - {name} Dataset')  # Set the title of the plot
    plt.xlabel('Time indices')  # Set the x-axis label
    plt.ylabel('Estimated Value')  # Set the y-axis label
    plt.legend()  # Show the legend
    plt.grid(True)  # Add a grid to the plot
    gc = plt.gcf()  # Get the current figure 
    wandb.log({f'{name}__temporal_plot': wandb.Image(gc)})  # Log the plot to Weights and Biases

    # plt.savefig('predictions_plot.png')  # Save the plot as an image file
    # plt.show()  # Display the plot
    # print("Predictions plot saved as 'predictions_plot.png'")  # Print a message to indicate the plot is saved 

    plt.close(gc)  # Close the figure to free up memory
    print(f'Prediction plot for {name} saved successfully!')  # Print a message to indicate the prediction plot is saved
    return None  # Placeholder for prediction plot function

def make_scatter_plot(predictions_df, name='scatter_plot'):
    """
    Function to create a scatter plot of the predictions.
    """
    print(f'Making scatter plot for {name}...')  # Print a message to indicate the scatter plot is being made

    # Make Scatter plots for the predictions 
    plt.figure(figsize=(12, 12))  # Create a figure for the scatter plot
    plt.scatter(predictions_df['Actual Values'], predictions_df['Model Estimation'], label='Model Estimation', color='green', alpha=0.5)  # Scatter plot for model estimation
    plt.scatter(predictions_df['Actual Values'], predictions_df['Model Raw Estimation'], label='Model Raw Estimation', color='purple', alpha=0.5)  # Scatter plot for model raw estimation
    # Draw XY line for reference 
    max_value = max(predictions_df['Actual Values'].max(), predictions_df['Model Estimation'].max(), predictions_df['Model Raw Estimation'].max())  # Get the maximum value for the x and y axes 
    plt.plot([0, max_value], [0, max_value], linestyle='--', label='y=x')  # Draw a dashed line for y=x reference
    plt.title(f'Scatter Plot of Estimations - {name} Dataset')  # Set the title of the scatter plot
    plt.xlabel('True Values')  # Set the x-axis label
    plt.ylabel('Estimated Values')  # Set the y-axis label
    plt.legend()  # Show the legend
    plt.grid(True)  # Add a grid to the scatter plot
    gc = plt.gcf()  # Get the current figure 
    wandb.log({f'{name}_scatter_plot': wandb.Image(gc)})  # Log the plot to Weights and Biases
    # plt.savefig('predictions_scatter_plot.png')  # Save the scatter plot as an image file
    # plt.show()  # Display the scatter plot
    # print("Predictions scatter plot saved as 'predictions_scatter_plot.png'")  # Print a message to indicate the scatter plot is saved
    plt.close(gc)  # Close the figure to free up memory
    print(f'Scatter plot for {name} saved successfully!')  # Print a message to indicate the scatter plot is saved
    return None

def plot_confusion_matrix(y_true, y_pred, classes, title='Confusion Matrix'): 
    """
    Function to plot the confusion matrix.
    """ 

    return None  # Placeholder for confusion matrix plotting function

def plot_scatter_plot(model, test_dataset, args): 
    """
    Function to create a scatter plot of the model's predictions.
    """
    print('Making scatter plot...')  # Print a message to indicate the scatter plot is being made

    # Get a sample batch from the test dataset
    sample_batch = next(iter(test_dataset))  # Get a sample batch from the test dataset
    inputs = sample_batch[0]  # Unpack the first element (the dict of inputs)

    # Make predictions using the model
    predictions = model(inputs, training=False)  # Get predictions from the model

    # Plotting the predictions
    plt.figure(figsize=(10, 5))
    plt.scatter(range(len(predictions)), predictions.numpy(), label='Predictions')  # Scatter plot of the predictions
    plt.title('Model Predictions')  # Set the title of the plot
    plt.xlabel('Sample Index')  # Set the x-axis label
    plt.ylabel('Prediction Value')  # Set the y-axis label
    plt.legend()  # Show legend
    plt.savefig(os.path.join(args.model_path, args.model_name, f'{args.model_name}_{args.experiment_number}_scatter.png'))  # Save the plot
    plt.show()  # Show the plot

    return None  # Placeholder for scatter plot function

# ---------------- Main Function ---------------- 

def execute_exp(args):

    # args = create_args()
    start_time = time.time()  # Record the start time of the experiment
    
    dataset, val_dataset, test_dataset = load_dataset(args)
    end_time = time.time()  # Record the end time of the experiment

    print(f"Dataset loading and Caching took {end_time - start_time:.2f} seconds.")  

    # # Take only 100 samples from the dataset for testing purposes 
    # print('Testing Sequence active... Only taking 100 samples from each dataset')
    # dataset = dataset.take(100)  # Take only 100 samples from the dataset for testing purposes 
    # val_dataset = val_dataset.take(100)  # Take only 100 samples from the validation dataset for testing purposes
    # test_dataset = test_dataset.take(100)  # Take only 100 samples from the test dataset for testing purposes


    # Shuffle and batch the training dataset 
    train_dataset = dataset.repeat().shuffle(buffer_size=100).batch(args.batch_size)  # Shuffle and batch the training dataset
    val_dataset = val_dataset.shuffle(buffer_size=100).batch(args.batch_size)  # Batch the validation dataset
    repeat_val_dataset = val_dataset.repeat()  # Repeat the validation dataset for validation steps
    test_dataset = test_dataset.batch(args.batch_size)

    # If we are having a GPU, I want to prefetch the data to the GPU for performance optimization 

    try:
        print("GPU is available, prefetching data to GPU for performance optimization...")
        # Prefetch to device for performance optimization, Needs to be the last step in pipeline
        train_dataset = train_dataset.apply(tf.data.experimental.prefetch_to_device('/device:GPU:0'))  # Prefetch the training dataset to the GPU for performance optimization 
        repeat_val_dataset = repeat_val_dataset.apply(tf.data.experimental.prefetch_to_device('/device:GPU:0'))  # Prefetch the validation dataset to the GPU for performance optimization
    except Exception as e:
        print(f"Error occurred while prefetching data to GPU: {e}")
        print("No GPU available, Fallback to prefetching data to CPU...")
        train_dataset = train_dataset.prefetch(tf.data.AUTOTUNE)  # Prefetch the training dataset to the CPU for performance optimization
        repeat_val_dataset = repeat_val_dataset.prefetch(tf.data.AUTOTUNE)  # Prefetch the validation dataset to the CPU for performance optimization
    
    # print('Creating a Test input for the model to initialize it...')  # Print a message to indicate the model is being initialized
    # sample_batch = next(iter(train_dataset))  # Get a sample batch from the dataset
    # inputs = sample_batch[0]  # Unpack the first element (the dict of inputs)

    # # print input shapes for all inputs                       
    # for key, value in inputs.items():
    #     print(f"Input {key} shape: {value.shape}") 

    
    # Create the model with the loaded dataset 
 
    print('Creating the MesoFormer model...')
    model = Mesoformer(**vars(args)) # Create the MesoFormer model with the specified parameters  
    # model(inputs)  # Call the model to ensure it builds correctly

    model_inputs = {
    'encoder_range': keras.Input(shape=(10, 173, 13), dtype='float32', name='encoder_range'),
    'encoder_no_range': keras.Input(shape=(10, 55), dtype='float32', name='encoder_no_range'),
    'decoder_input': keras.Input(shape=(1, 2), dtype='float32', name='decoder_input'),
    'radar_input': keras.Input(shape=(454, 798, 1), dtype='float32', name='radar_input')
    }
    # Create the model with the specified inputs
    outputs = model(model_inputs)  # Get the outputs from the model
    # Unpack the outputs
    rr = outputs[0]  # Regression output
    classifier = outputs[1]  # Classification output
    rrr = outputs[2]  # Additional regression output (if needed)
    # Create the model with the specified inputs and outputs
    model = keras.Model(inputs=model_inputs, outputs=[rr, classifier, rrr])  # Create the Keras model with the specified inputs and outputs
    print("Model created successfully!")  # Print a message to indicate the model is created

    dummy = {
        "decoder_input":    tf.zeros([1, 1, 2], dtype=tf.float32),
        "encoder_no_range": tf.zeros([1, 10, 55], dtype=tf.float32),
        "encoder_range":    tf.zeros([1, 10, 173, 13], dtype=tf.float32),
        "radar_input":      tf.zeros([1, 454, 798, 1], dtype=tf.float32),
    }
    _ = model(dummy, training=False)  # forces build
    # model.summary(expand_nested=True, show_trainable=True, line_length=150)
    # print(model.summary(expand_nested=True))  # Print the model summary to see the architecture and parameters

    print("Compiling the model...")  # Print a message to indicate the model is being compiled

    # Check if the loss functions are readable by Keras
    args.loss = check_loss_keras_readable(args.loss)  # Check if the loss functions are readable by Keras
    args.metrics = check_metrics_keras_readable(args.metrics)  # Check if the metrics are readable by Keras


    # compile the model with the specified optimizer and loss function
    model.compile(optimizer=tf.keras.optimizers.AdamW(learning_rate=args.learning_rate, 
                                                      clipnorm=args.clipnorm, 
                                                      weight_decay=1e-4
                                                      ),  # Use AdamW optimizer with a learning rate and gradient clipping
                    loss=args.loss,  # Use Mean Squared Error for regression and Binary Crossentropy for classification
                    metrics=args.metrics,  # Use Root Mean Squared Error for regression and Binary Accuracy for classification
                    loss_weights=args.loss_weights,  # Set the loss weights for each output
                    )  # Compile the model with a simple loss and metrics
    print("Model compiled successfully!")  # Print a message to indicate successful compilation

    # Early stopping
    early_stopping = tf.keras.callbacks.EarlyStopping(monitor='val_loss', 
                                                      mode='min', 
                                                      patience=args.patience, 
                                                      restore_best_weights=True)

    # LR scheduler 
    reduce_lr = ReduceLROnPlateau(
                                    monitor='val_loss',    
                                    factor=0.5,           
                                    patience=5,           
                                    min_lr=5e-7,           
                                    verbose=1
                                    )

    ## Model Summary
    # print(model.summary(expand_nested = True))  # Print the model summary to see the architecture and parameters

    # Fit the model to the dataset
    history = model.fit(train_dataset,
            epochs=args.epochs,
            validation_data = repeat_val_dataset,  # Use the validation dataset for validation
            steps_per_epoch=args.steps_per_epoch,
            validation_steps=args.validation_steps,  # Set validation steps
            verbose=1,    
            callbacks=[
                early_stopping,  # Use early stopping to prevent overfitting
                WandbMetricsLogger(),  # Log the metrics to Weights and Biases
                reduce_lr,  # Use the learning rate scheduler
            ]
        ) 

    print('Model trained successfully')     
    
    history_df = pd.DataFrame(history.history)
    
    # save_load_check(model)

    # Save the model if specified
    # Save the model and history 
    if args.save_model:
        try:
            # Save the model 
            model.save(os.path.join(args.model_path, f'{args.model_name}saved.keras'))
            print('Model saved successfully at', os.path.join(args.model_path, f'{args.model_name}saved.keras'))  # Print a message to indicate the model is saved
            
            # Save the history
            history_df.to_csv(os.path.join(args.model_path, f'{args.model_name}_{args.experiment_number}_history.csv'), index=False)
            print('History saved successfully')
        except Exception as e:
            print(f"Error saving model or history: {e}")
            print('Model or history not saved, continuing with the experiment Inference')  
            pass 
    

    # Test the model on the test dataset
    print('Testing the model on the test dataset...')
    test_dataset = test_dataset.prefetch(tf.data.AUTOTUNE)  # Prefetch the test dataset to the CPU for performance optimization
    
    # Evaluate the model on the test dataset
    test_metrics = model.evaluate(test_dataset, verbose=1)  # Evaluate the model on the test dataset 
    print(f"Test Metrics: {test_metrics}")  # Print the test loss and metrics 
    # Log the test loss and metrics to Weights and Biases
    wandb.log({'test_metrics': test_metrics})
    print('Model testing completed')  # Print a message to indicate the model testing is completed

    # ---------------- TEST Predictions ----------------
    # TEST predictions 
    print('Making predictions on the test dataset...')  # Print a message to indicate predictions are being made
    test_predictions = model.predict(test_dataset, verbose=1)  # Make predictions on the test dataset
    test_predictions = np.stack(test_predictions, axis=1)  # Stack the predictions along the first axis to create a batch of predictions
    # test_predictions = np.array(test_predictions)  # Convert the predictions to a numpy array
    test_predictions = test_predictions.squeeze()  # Unbatch the predictions to get the predicted values and classes
    predictions_df = pd.DataFrame(test_predictions, columns=['Model Estimation', 'Classifier', 'Model Raw Estimation'])
    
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
    # predictions_df.to_csv('predictions_new.csv', index=False)  # Save the predictions DataFrame to a CSV file 
    make_prediction_plot(predictions_df, name='TEST')  # Call the function to make a Temporal plot
    make_scatter_plot(predictions_df, name='TEST')  # Call the function to make a scatter plot

    # ---------------- VALIDATION Predictions ----------------
    # VALIDATION predictions
    print('Making predictions on the validation dataset...')  # Print a message to indicate predictions are being made
    valid_predictions = model.predict(val_dataset, verbose=1)  # Make predictions on the validation dataset
    valid_predictions = np.stack(valid_predictions, axis=1)  # Stack the predictions along the first axis to create a batch of predictions
    # valid_predictions = np.array(valid_predictions)  # Convert the predictions to a numpy array
    valid_predictions = valid_predictions.squeeze()  # Unbatch the predictions to get the predicted values and classes
    actual_values = []  # Initialize a list to store actual values
    actual_class = []  # Initialize a list to store actual classes
    val_predictions_df = pd.DataFrame(valid_predictions, columns=['Model Estimation', 'Classifier', 'Model Raw Estimation'])  # Create a DataFrame from the validation predictions
    for batch in val_dataset:
        actual_values.extend(batch[1][0].numpy())  # Assuming 'label' is the key for actual values in the dataset
        actual_class.extend(batch[1][1].numpy())  # Assuming 'class' is the key for actual classes in the dataset
    val_predictions_df['Actual Values'] = actual_values[:len(val_predictions_df)]  # Add actual values to the DataFrame, ensuring the length matches predictions
    val_predictions_df['Actual Class'] = actual_class[:len(val_predictions_df)]  # Add actual classes to the DataFrame, ensuring the length matches predictions 
    
    make_prediction_plot(val_predictions_df, name= 'VALIDATION')  # Call the function to make a prediction plot for validation data
    make_scatter_plot(val_predictions_df, name='VALIDATION')  # Call the function to make a scatter plot for validation data

    # --------------- TRAIN Predictions ----------------
    print('Making predictions on the training dataset...')  # Print a message to indicate predictions
    # Training dataset without repeating and shuffling for predictions 
    dataset = dataset.batch(args.batch_size).prefetch(tf.data.AUTOTUNE)  # Batch the dataset for predictions
    # Train Predictions
    train_predictions = model.predict(dataset, verbose=1)  # Make predictions on the training dataset
    train_predictions = np.stack(train_predictions, axis=1)  # Stack the predictions along the first axis to create a batch of predictions
    # train_predictions = np.array(train_predictions)  # Convert the predictions to a numpy array
    train_predictions = train_predictions.squeeze()  # Unbatch the predictions to get the predicted values and classes
    actual_values = []  # Initialize a list to store actual values
    actual_class = []  # Initialize a list to store actual classes
    train_predictions_df = pd.DataFrame(train_predictions, columns=['Model Estimation', 'Classifier', 'Model Raw Estimation'])  # Create a DataFrame from the training predictions
    for batch in dataset:
        actual_values.extend(batch[1][0].numpy())
        actual_class.extend(batch[1][1].numpy())  # Assuming 'class' is the key for actual classes in the dataset
    train_predictions_df['Actual Values'] = actual_values[:len(train_predictions_df)]  # Add actual values to the DataFrame, ensuring the length matches predictions
    train_predictions_df['Actual Class'] = actual_class[:len(train_predictions_df)]  # Add actual classes to the DataFrame, ensuring the length matches predictions
    print("Train Predictions DataFrame created with actual values")  # Print a message to indicate the DataFrame is created
    # Save the predictions DataFrame to a CSV file
    # train_predictions_df.to_csv('train_predictions_new.csv', index=False)  # Save the predictions DataFrame to a CSV file
    
    make_prediction_plot(train_predictions_df, name= 'TRAIN')  # Call the function to make a prediction plot for training data
    make_scatter_plot(train_predictions_df, name='TRAIN')  # Call the function to make a scatter plot for training data 

    return None

if __name__ == "__main__":
    '''
    Program execution starts here.
    '''
    print('Starting the MesoFormer Experiment...')

    # Create the parser for the command line arguments. 
    args = create_args() 
    
    #Initialize Weights and Biases 
    run_name, args = build_run_name(args)
    # tag_list = build_run_tags(args)
    
    print(run_name)
    
    run = wandb.init(entity='ai2es',     
               project = 'MesoFormer',
               name=run_name, 
               dir='/scratch/vishnupk/wandb', 
               config=args,
               job_type='Evaluation',
               tags=['Transformer', 'MesoFormer', 'Train'],
               )
        
    # use GPU if available 
    if "CUDA_VISIBLE_DEVICES" not in os.environ.keys():
        tf.config.set_visible_devices([], 'GPU')
        print('NO VISIBLE DEVICES!!!!')
    
    else:
        print('CUDA_VISIBLE_DEVICES:', os.environ["CUDA_VISIBLE_DEVICES"])

    # GPU check
    visible_devices = tf.config.get_visible_devices('GPU') 
    print('Visible devices in Tensorflow:', visible_devices) 

    n_visible_devices = len(visible_devices)
    print('GPUS:', visible_devices)
    if n_visible_devices > 0:
        for device in visible_devices:
            tf.config.experimental.set_memory_growth(device, True)
        print('We have %d GPUs\n'%n_visible_devices)
    else:
        print('NO GPU')
    
    # # Before creating the model
    # tf.config.threading.set_intra_op_parallelism_threads(16)
    # tf.config.threading.set_inter_op_parallelism_threads(16)
    
    # Check the arguments to make sure they are correct and make changes if necessary. 
    print(args)

    if not args.nogo:
        # Run the model
        
        print('Executing...')
        execute_exp(args)

    run.finish()