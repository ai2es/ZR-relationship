import xarray as xr
import argparse 
import numpy as np 
import tensorflow as tf 
from model_support import * 
import os
import re 
import tensorflow as tf 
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
from keras_hub.layers import TransformerEncoder, TransformerDecoder
from Encoding import LatLonEmbedding 
import matplotlib.pyplot as plt 
from dataset_loader import DatasetLoaderV3 as DatasetLoader   

from model_support import * 

from utils import get_next_experiment_number
import warnings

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

def create_args():
    """
    Function to return the args for the model.
    """
    parser = argparse.ArgumentParser(description='Train a Transformer model on mesonet, radiometer and radar dataset.', fromfile_prefix_chars='@') 
    
    # -------------- Dataset Paths --------------  

    # We will only use the created TF_dataset. A lot of preprocessing is done in the create_radar_tf_dataset.py script. 
    parser.add_argument("--dataset_path", type=str, default="/home/vishnupk/ai2es/vishnupk/mesoformer/radar/", help="Path to the radar dataset directory")
    parser.add_argument("--cache_dir", type=str, default=None, help="Path to the cache directory")

    # -------------- Model Parameters -------------- 

    parser.add_argument('--d_model', type=int, default=512, help='Dimension of the model')
    parser.add_argument('--num_layers', type=int, default=6, help='Number of layers in the model')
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
    parser.add_argument('--learning_rate', type=float, default=0.00001, help='Learning rate for the model')
    # Since it is a combination problem we want to set the metrics by default to 'mae' and 'binary_accuracy' 
    # parser.add_argument('--metrics', type=list_of_strings, default='rmse', help='Metrics to use for the model')
    parser.add_argument('--optimizer', type=str, default='adam', help='Optimizer to use for the model')
    parser.add_argument('--steps_per_epoch', type=int, default=100, help='Steps per epoch for training') 
    parser.add_argument('--patience', type=int, default=20, help='Patience for early stopping')
    parser.add_argument('--epochs', type=int, default=1000, help='Number of epochs to train the model')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size for training')
    parser.add_argument('--validation_split', type=float, default=0.2, help='Validation split for the model')
    parser.add_argument('--testing_split', type=float, default=0.2, help='Testing split for the model') 
    parser.add_argument('--validation_steps', type=int, default=100, help='Number of validation steps per epoch') 
    parser.add_argument('--clipnorm', type=float, default=0.0001, help='Clipnorm for the optimizer') 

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

def load_dataset(args):
    """
    Function to load the dataset from the specified path.
    """
    args.dataset_path

    # list all the folders in the dataset path 
    folders = sorted(glob.glob(os.path.join(args.dataset_path, '*')))  # Get all the folders in the directory 

    # search in subfolders for files as the dataset might be stored in subfolders 
    files = []
    for folder in folders:
        files.extend(glob.glob(os.path.join(folder, '*_tfdataset')))  # Get all the tfdataset files in each subfolder
    files = sorted(files)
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

        # cache_name = args.cache_dir + '/' + f"dataset_{i}_{int(time.time())}"
        # temp_data = tf.data.Dataset.load(file).cache(cache_name)  # Load the dataset file and cache it if cache_dir is provided
        
        if args.cache_dir is not None:
            if args.cache_dir=='RAM':
                # If cache_dir is 'RAM', load the dataset file into memory
                temp_data = tf.data.Dataset.load(file).cache()
            else:
                cache_name = args.cache_dir + '/' + f"dataset_{i}_{int(time.time())}"
                temp_data = tf.data.Dataset.load(file).cache(cache_name)
                print(cache_name)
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


    # sample from datasets instead 
    train_dataset = tf.data.Dataset.sample_from_datasets(train_datasets)  # Sample from the datasets with equal weights 
    validation_dataset = tf.data.Dataset.sample_from_datasets(validation_datasets)
    test_dataset = tf.data.Dataset.sample_from_datasets(test_datasets)

    # Filter Unusual shapes 
    train_dataset = train_dataset.filter(filter_by_shape)  # Filter the dataset to keep only the samples with the expected shapes
    validation_dataset = validation_dataset.filter(filter_by_shape)
    test_dataset = test_dataset.filter(filter_by_shape)

    # Filter NaN and Inf values
    train_dataset = train_dataset.filter(filter_finite)
    validation_dataset = validation_dataset.filter(filter_finite)
    test_dataset = test_dataset.filter(filter_finite)

    # Add weights to the dataset 
    train_dataset = train_dataset.map(add_weights, num_parallel_calls=tf.data.AUTOTUNE)  # Add weights to the training dataset
    validation_dataset = validation_dataset.map(add_weights, num_parallel_calls=tf.data.AUTOTUNE)  # Add weights to the validation dataset
    test_dataset = test_dataset.map(add_weights, num_parallel_calls=tf.data.AUTOTUNE)  # Add weights to the test dataset


    print("Successfully Loaded dataset")  # Print the number of samples in the dataset

    return train_dataset, validation_dataset, test_dataset  # Return the loaded datasets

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
    weights = tf.where(tf.equal(y1_float, 0.0), tf.constant(0.1, dtype=tf.float32), tf.constant(1.0, dtype=tf.float32))
    return inputs, y, weights

def execute_exp():
    args = create_args()
    start_time = time.time()  # Record the start time of the experiment
    dataset, val_dataset, test_dataset = load_dataset(args)
    end_time = time.time()  # Record the end time of the experiment

    print(f"Dataset loading and Caching took {end_time - start_time:.2f} seconds.")  

    # Shuffle and batch the training dataset 
    train_dataset = dataset.repeat().shuffle(buffer_size=100).batch(args.batch_size).prefetch(tf.data.AUTOTUNE)  # Shuffle and batch the training dataset
    val_dataset = val_dataset.shuffle(buffer_size=100).batch(args.batch_size).prefetch(tf.data.AUTOTUNE)  # Batch the validation dataset
    test_dataset = test_dataset.batch(args.batch_size).prefetch(tf.data.AUTOTUNE)  # Batch the test dataset 


    model = keras.models.load_model('Transformer.keras')  # Load the model with the specified arguments

    sample_batch = next(iter(train_dataset))  # Get a sample batch from the dataset
    inputs = sample_batch[0]  # Unpack the first element (the dict of inputs)

    # initialize the model with the input shape 
    model(inputs)  # Run the model on the sample batch to ensure it works correctly

    preds_reg, preds_class = model.predict(test_dataset)  # Run the model on the test dataset for prediction

    print(f"Shape of predictions: {preds_reg.shape}, {preds_class.shape}")  # Print the shape of the predictions 

    # Reshape to 1 dimensional array 
    preds_reg = preds_reg.reshape(-1)
    preds_class = preds_class.reshape(-1)    

    # Save the predictions to a csv file
    preds_df = pd.DataFrame({'preds_reg': preds_reg, 'preds_class': preds_class})
    preds_df.to_csv('predictions.csv', index=False)  # Save the predictions to a csv file

    return None  # Return the predictions dataframe

if __name__ == "__main__":
    # Execute the experiment
    execute_exp()

    exit()   