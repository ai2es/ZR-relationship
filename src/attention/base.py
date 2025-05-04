import os
import re
import tensorflow as tf 
import numpy as np 
import pandas as pd 
import xarray as xr 
import argparse 
import wandb 
from wandb.integration.keras import WandbMetricsLogger, WandbModelCheckpoint 
import datetime
import keras 
from keras_hub.layers import TransformerEncoder, TransformerDecoder
from Encoding import LatLonEmbedding 
import matplotlib.pyplot as plt 
from dataset_loader import DatasetLoaderV3 as DatasetLoader   

from utils import get_next_experiment_number
import warnings
# warnings.filterwarnings("ignore", category=RuntimeWarning)
# Arguments

def list_of_strings(arg):
    '''
    This function converts a string of comma separated values into a list of strings. 
    It is used to parse the command line arguments. 
    '''
    return arg.split(',')

def create_parser():
    '''
    This is the function that creates the argument parser for the script.
    It uses argparse to create a command line interface for the script. 
    The arguments are used to configure the training of the model.  
    '''
    parser = argparse.ArgumentParser(description='Train a Transformer model on mesonet dataset.', fromfile_prefix_chars='@') 

    # paths 
    # parser.add_argument('--data_dir', type=str, default='/home/vishnupk/ai2es/vishnupk/mesonet/radar/', help='Directory containing the dataset')
    # parser.add_argument('--radar_path', type=str, default='/home/vishnupk/ai2es/vishnupk/mesonet/radar_images/', help='Path to the radar images')
    # parser.add_argument('--mesonet_path', type=str, default='/home/vishnupk/ai2es/vishnupk/mesonet/radar/', help='Path to the mesonet data')
    # parser.add_argument('--radiometer_path', type=str, default='/home/vishnupk/ai2es/vishnupk/mesonet/radiometer/', help='Path to the radiometer data')
    
    # # local paths 
    parser.add_argument('--data_dir', type=str, default='/mnt/z/vishnupk/mesonet/radar/', help='Directory containing the dataset')
    parser.add_argument('--radar_path', type=str, default='/mnt/z/vishnupk/mesonet/radar_images/', help='Path to the radar images')
    parser.add_argument('--mesonet_path', type=str, default='/mnt/z/vishnupk/mesonet/radar/', help='Path to the mesonet data')
    parser.add_argument('--radiometer_path', type=str, default='/mnt/z/vishnupk/mesonet/radiometer/', help='Path to the radiometer data')

    # Dataset 
    parser.add_argument('--save_dataset', action='store_true', help='Save the dataset after loading it')
    parser.add_argument('--save_path', type=str, default='/mnt/z/vishnupk/dataset/transformer/', help='Path to save the dataset')

    # start and end time 
    parser.add_argument('--start_time', type=str, default='2020-01-01 00:00:00', help='Start time for the data')
    parser.add_argument('--end_time', type=str, default='2021-01-01 00:00:00', help='End time for the data')
    parser.add_argument('--station_list', type=list_of_strings, default='VOOR,DUAN', help='List of stations to use for training')
    
    # Add the arguments for the model 
    parser.add_argument('--model', type=str, default='Transformer', help='Model to use for training')
    parser.add_argument('--num_layers', type=int, default=6, help='Number of layers in the model')
    parser.add_argument('--num_heads', type=int, default=4, help='Number of heads in the model')
    parser.add_argument('--d_model', type=int, default=128, help='Dimension of the model')
    parser.add_argument('--dff', type=int, default=512, help='Dimension of the feed forward network')
    parser.add_argument('--dropout_rate', type=float, default=0.5, help='Dropout rate for the model')
    parser.add_argument('--activation', type=str, default='elu', help='Activation function to use for the model')
    parser.add_argument('--num_epochs', type=int, default=4, help='Number of epochs to train the model')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size for training')

    # Add the arguments for the training
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='Learning rate for the model')
    parser.add_argument('--loss', type=str, default='mse', help='Loss function to use for the model')
    parser.add_argument('--metrics', type=list_of_strings, default='rmse', help='Metrics to use for the model')
    parser.add_argument('--optimizer', type=str, default='adam', help='Optimizer to use for the model')
    parser.add_argument('--steps_per_epoch', type=int, default=100, help='Steps per epoch for training') 
    parser.add_argument('--patience', type=int, default=20, help='Patience for early stopping')

    # Add the arguments for saving the model 
    parser.add_argument('--save_model', action='store_true', help='Save the model after training')
    parser.add_argument('--model_path', type=str, default='/scratch/vishnupk/models/', help='Path to save the model')
    parser.add_argument('--model_name', type=str, default='Transformer', help='Name of the model to save')
    # cache operations 
    parser.add_argument('--cache_path', type=str, default='/home/vishnupk/ai2es/vishnupk/mesonet/radar/', help='Path to the cache directory') 
    parser.add_argument('--cache', action='store_true', help='Use cache for the data') 

    # Experiment control 
    parser.add_argument('--experiment_number', type=int, default=0, help='Experiment Number for logging')

    # No-go flag to skip the execution of the experiment 
    parser.add_argument('--nogo', action='store_true', help='Skip the execution of the experiment') 
    parser.add_argument('--sooner', action='store_true', help='Run the experiment on sooner')

    return parser.parse_args()  

def check_args(args):
    '''
    This function checks the arguments passed to the script and makes sure they are correct. 
    It also makes changes to the arguments if necessary. 
    '''
    # Check if the data directory exists 
    if not os.path.exists(args.data_dir):
        raise ValueError(f"Data directory {args.data_dir} does not exist. Please check the path and try again.") 
    
    return args

def build_run_name(args): 
    '''
    This function builds the run name for the experiment. 
    The run name is used to identify the experiment in Weights and Biases. 
    It uses the experiment number, model name, start time and end time to build the run name.
   '''
    # Check if the experiment number file exists, if not create it 
    experiment_number = get_next_experiment_number('experiment_number.txt') 
 
    # build the run name
    if not args.sooner:
        run_name = "Local"
    else:
        run_name = ""
        
    run_name += f"{experiment_number}_Transformer_{args.station_list[0]}_{args.start_time}_{args.end_time}"
    run_name = run_name.replace(':', '_')

    args.experiment_number = experiment_number   
    
    return run_name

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

# Data Loading and Preprocessing 

def get_all_Stations(args):
    data = []
    for station in args.station_list:
        new_data = load_data(station)
        new_data = new_data.set_coords('station')
        data.append(new_data)

    combined_data = xr.concat(data, dim = 'stationID') 

    return combined_data     

def load_data(station):
    '''
    @param: args: parser object that contains the paths to the data sources   
    @return: radar_data, mesonet_data, radiometer_data 
    
    This function loads the data from the paths provided in the parser object. 
    
    '''
    
    # Check if the paths exist 
    if not os.path.exists(args.radar_path):
        raise ValueError(f"The radar path {args.radar_path} does not exist")
    
    
    if not os.path.exists(args.mesonet_path):
        raise ValueError(f"The mesonet path {args.mesonet_path} does not exist")
    
    
    if not os.path.exists(args.radiometer_path):
        raise ValueError(f"The radiometer path {args.radiometer_path} does not exist")
    
    
    # Load the data from the paths, we will read the mesonet data first as these files have reference to radar data. 
    mesonet_data = load_mesonet_data(station)
    
    # Add Time Encoding to the mesonet data 
    mesonet_data = mesonet_data.assign(sin_time_of_day = np.sin(2*np.pi*mesonet_data.time_5M.dt.hour/24))
    mesonet_data = mesonet_data.assign(cos_time_of_day = np.cos(2*np.pi*mesonet_data.time_5M.dt.hour/24)) 
    mesonet_data = mesonet_data.assign(sin_day_of_year = np.sin(2*np.pi*mesonet_data.time_5M.dt.dayofyear/365)) 
    mesonet_data = mesonet_data.assign(cos_day_of_year = np.cos(2*np.pi*mesonet_data.time_5M.dt.dayofyear/365))
    
    # # Load the radiometer data, this data is independent but we will merge the data with mesonet data to have even time slices. 
    # radiometer_data = load_radiometer_data()
    
    # # Merge Mesonet and Radiometer data 
    # liquid_data = get_radiometer_liquid(radiometer_data, mesonet_data.time_5M) 
    
    # # Add the liquid data to the mesonet data 
    # mesonet_data = mesonet_data.assign(liquid = liquid_data) 
    
    return mesonet_data

def load_mesonet_data(station):
    '''
    @param: args: parser object that contains the paths to the data sources 
    @return: mesonet_data 
    
    This function loads the mesonet data from the path provided in the parser object.  
    it handles data loading for multiple years and multiple files.  
    '''
    start_time = datetime.datetime.strptime(args.start_time, '%Y-%m-%d %H:%M:%S') 
    end_time = datetime.datetime.strptime(args.end_time, '%Y-%m-%d %H:%M:%S') 

    datasets = [] 
    
    
    if(start_time.year == end_time.year):
        count = range(start_time.year, start_time.year + 1)
    else:
        count = range(start_time.year, end_time.year)
    
    for year in count:
            datasets.append(f'{args.mesonet_path}{year}/radar_{station}.nc')

    print(datasets)
    # check if all paths are valid, else remove them 
    for path in datasets: 
        if not check_path_for_xr(path): 
            print(f'File Error: No data for {path} from datasets, removing it')
            datasets.remove(path)

    if len(datasets) == 0: 
        print('No data found') 
    elif len(datasets) == 1: 
        mesonet_data = xr.open_dataset(datasets[0])
    else:
        mesonet_data = xr.open_mfdataset(datasets, combine='by_coords') 

    # Time slice the data 
    mesonet_data = mesonet_data.sel(time_5M=slice(start_time, end_time))
    
    
    return mesonet_data

def check_path_for_xr(path):
    '''
    @param: path: path to the file
    @return: True/False 
    
    This function checks if the path is valid for xarray data loading. 
    It is a subfunction for loading mesonet data. 
    '''
    try:
        ds = xr.open_dataset(path)
        return True
    except:
        return False

def add_precip_rate(data):
    '''
    @param: data: xarray data 
    @return: data with precip rate added 

    This function adds the precip rate to the data. 
    '''
    temp_data = data.precip_total.diff('time_5M', label='lower')
    temp_data = temp_data.fillna(0)
    temp_data = temp_data.where(temp_data > 0.0, temp_data, 0) 

    data = data.assign(precip_rate = temp_data) 

    # Drop if precip rate is nan 
    data = data.where(data.precip_rate.notnull(), drop=True) 
    
    # # Drop the data with precip rate less than 0.1 
    # data = data.where(data.precip_rate > 0.1, drop=True)
    print(data)

    return data

def filter_nonzero_y(inputs,y):
    '''
    This function filters the data to remove the rows where the target variable is zero.
    It is used to remove the rows where the target variable is zero. 
    '''
    return tf.not_equal(y, 0) 

def filter_zero_y(inputs,y):
    '''
    This function filters the data to keep only the rows where the target variable is zero.
    It is used to keep only the rows where the target variable is zero. 
    '''
    return tf.equal(y, 0)

def build_tf_dataset(data):
    '''
    This function builds the tf dataset from the xarray data.
    It is used to convert the xarray data into a format that can be used by TensorFlow.
    '''
    # Convert the xarray data to a pandas dataframe
    data = data.to_dataarray()
    data = data.transpose('time_5M', 'stationID', 'variable')
    print('Converted data to dataarray')

    # convert all data to float16 to save memory
    data = data.astype('float16')

    # pick a random station to mask for each example
    examples, stations, v = data.shape
    print('Picking random station to mask...')
    dim0 = np.arange(examples)

    # pick a random station for each example 
    a = np.random.randint(0, stations, size=(examples,))

    # # Lets set up a single station for the test dataset 
    # # pick the second station for the test dataset 
    # b = np.ones_like(a) 

    # Drop examples with precip rate less than 0.1
    # data = data.where(data.precip_rate > 0.1, drop=True)

    # mask the data for a random station
    ## extract precip value
    print('Masking the data...')
    y = data[:,:, -1].values.astype('float32') # Keep target as float32
    y = y[dim0, a] # get the precip value for the station to be predicted

    # Sanity check for y to not have negative rainfall (end of day)
    y = np.where(y < 0, 0, y) 

    print('Shape of y with dim0:', y.shape)

    # y = y.expand_dims(axis=-1)
    decoder = data[:, :, :2].values.astype('float32')  # get the first two variables for the decoder (lat and lon for the station to be predicted)
    decoder = decoder[dim0, a]  # get the lat and lon for the station to be predicted
    decoder = np.expand_dims(decoder, axis=1)  # convert to rank 3 by adding a new axis
    print('Shape of decoder with dim0:', decoder.shape)

    # Optimized masking operation
    mask_indices = xr.DataArray(a, dims=['time_5M'])
    stations_dim = data.dims[1] # 'stationID' is the second dimension after transpose
    masked_stations = xr.DataArray(np.arange(data.sizes[stations_dim]), dims=[stations_dim])

    # Create a boolean mask where True indicates the station to be masked
    mask = (masked_stations == mask_indices)

    # Expand the mask to have the same dimensions as data (excluding the last variable)
    expanded_mask = mask.expand_dims({'variable': data['variable'].values[:-1]})

    # Convert the DataArray to float and then apply the mask by setting values to NaN
    data_masked = data[:, :, :-1].astype(np.float16).where(~expanded_mask, np.nan)

    # Replace the original data (excluding the last variable) with the masked version
    data[:, :, :-1] = data_masked.values

    # Get the mask for the data
    mask = np.isnan(data[:, :, :-1])
    data = np.nan_to_num(data)
    rain_mask = np.where(data[:, :, :-1] > 0.1, 1, 0) # create a mask for rain 
    # Check the data for NaN values and drop them
    data = data.astype('float32')
    # Check if there are any NaN values in the data
    if np.isnan(data).any():
        print('Data contains NaN values')
    else:
        print('Data does not contain NaN values')
    print('Converting data to tf dataset...')
    
    inputs = {
        'encoder_inputs': data[:, :, :-1],
        'decoder_inputs': decoder
    }

    labels = {
        'rain_mask': rain_mask,
        'y': y
    }

    # Convert the data to a tf dataset
    tf_dataset = tf.data.Dataset.from_tensor_slices((inputs, labels)) # converting to numpy array? 
    # tf.data.Dataset.gen 

    print('Converted data to tf dataset!')
    return tf_dataset, mask

def build_tf_dataset_v1(data): 
    '''
    This function builds the tf dataset from the xarray data. 
    It is used to convert the xarray data into a format that can be used by TensorFlow. 
    '''
    # Convert the xarray data to a pandas dataframe 
    data = data.to_dataarray() 
    data = data.transpose('time_5M', 'stationID', 'variable')  
    print('Converted data to dataarray')
    # convert all data to float32 
    data = data.astype('float32') 

    # pick a random station to mask for each example
    examples, stations, v = data.shape 
    print('Picking random station to mask...')
    dim0 = np.arange(examples)
    a = np.random.randint(0, stations, size=(examples,))  

    # Drop examples with precip rate less than 0.1 
    # data = data.where(data.precip_rate > 0.1, drop=True) 

    # mask the data for a random station
    ## extract precip value 
    print('Masking the data...')
    y = data[:,:, -1].values 
    y = y[dim0, a] # get the precip value for the station to be predicted 
    print('Shape of y with dim0:', y.shape) 

    # y = y.expand_dims(axis=-1)    
    decoder = data[:, :, :2].values  # get the first two variables for the decoder (lat and lon for the station to be predicted)  
    decoder = decoder[dim0, a]  # get the lat and lon for the station to be predicted 
    decoder = np.expand_dims(decoder, axis=1)  # convert to rank 3 by adding a new axis
    print('Shape of decoder with dim0:', decoder.shape) 

    # mask the data for the station to be predicted
    data[dim0, a, :-1] = np.nan

    # Get the mask for the data 
    mask = np.isnan(data[:, :, :-1]) 
    data = np.nan_to_num(data) 

    # Check the data for NaN values and drop them 
    data = data.astype('float32')
    # Check if there are any NaN values in the data
    if np.isnan(data).any():
        print('Data contains NaN values')
    else:
        print('Data does not contain NaN values')


    print('Converting data to tf dataset...') 
    # Convert the data to a tf dataset
    tf_dataset = tf.data.Dataset.from_tensor_slices(((data[:, :, :-1], decoder), y))
    print('Converted data to tf dataset!')
    return tf_dataset, mask


# Model Building 

def build_transformer_model(sample_input, num_heads,num_layers = 6, d_model=64):

    print('Building the transformer model...')
    print('Recieved shapes for encoder and decoder inputs as follows...') 
    # print(en_input_shape, de_input_shape)

    shape1 = sample_input[0].shape 
    shape2 = sample_input[1].shape 
    # print('Encoder input shape: ', shape1) 
    # print('Decoder input shape: ', shape2) 
    
    

    en_input = keras.Input(shape=(shape1), name='encoder_inputs')
    de_input = keras.Input(shape=(shape2), name='decoder_inputs')

    # NY STATE BORDERS:     "min_lat": 40.4772, "max_lat": 45.0153, "min_lng": -79.7624, "max_lng": -71.7517
    # Embedding layer
    encoder_inputs = LatLonEmbedding(d_model=d_model, max_lat=45.0153, max_lon=-71.7517, min_lat=40.4772, min_lon=-79.7624)(en_input) 
    decoder_inputs = LatLonEmbedding(d_model=d_model, max_lat=45.0153, max_lon=-71.7517, min_lat=40.4772, min_lon=-79.7624)(de_input) 

    # Encoder
    en_attn = []

    # Encoder takes the decoder output as context
    for i in range(num_layers):
        encoder_inputs= TransformerEncoder(num_heads=num_heads, intermediate_dim=d_model)(encoder_inputs)
        # attn_score = encoder_inputs[1] 
        # encoder_inputs = encoder_inputs[0] 
        # en_attn.append(attn_score) 
        # print('Encoder layer:', i+1)
        # print(attn_scores)
    
    # Decoder
    decoder_outputs = TransformerDecoder(num_heads=num_heads, intermediate_dim=d_model)(decoder_inputs, encoder_inputs)
    # print('Decoder layer:', 1) 
    # print(attn_scores) 

    for i in range(num_layers - 1):
        # Decoder takes the encoder output as context
        decoder_outputs= TransformerDecoder(num_heads=num_heads,intermediate_dim=d_model)(decoder_outputs, encoder_inputs)
        # print('Decoder layer:', i+2) 
        # print(attn_scores) 
    
    # inter_outputs = keras.layers.Dense(1)(decoder_outputs)  

    #flatten the sequence dimension 
    inter_outputs = keras.layers.Flatten()(decoder_outputs) 
    # output layer 
    out = keras.layers.Dense(1, activation='elu')(inter_outputs) 
    # ELU + 1 
    out = out + 1 

    out2 = keras.layers.Dense(32, activation='elu')(inter_outputs) 

    classification_out = keras.layers.Dense(1, activation='sigmoid')(out2) 


# ################################################
    # # Segment to classification model 
    # en_dense = keras.layers.Flatten()(en_input) 
    # de_dense = keras.layers.Flatten()(de_input) 

    # class_out = keras.layers.Concatenate()([en_dense, de_dense]) 
    # class_out = keras.layers.Dense(1, activation='sigmoid')(class_out)
    
    # out = out * out2 # combine the two outputs  
# ##################################################
    model = keras.Model(inputs=[en_input, de_input], outputs= [classification_out, out]) 
    
    return model

def build_model(args, inputs):
    '''
    This function builds the model for the experiment. 
    It uses the arguments passed to the script to build the model. 
    The model is a transformer model with the specified number of layers, heads and dimensions. 
    '''

    if isinstance(inputs, tuple): 
        print('Inputs are a tuple, Must be for the Transformer Architecture.. With encoder and decoder inputs') 

    else:
        input_shape = inputs.shape     

    # Build the model

    if args.model == 'Transformer':
        model = build_transformer_model(inputs, num_heads=args.num_heads, d_model=args.d_model, num_layers=args.num_layers) 
    else:
        raise ValueError(f"Model {args.model} not supported. Please check the model name and try again.")

    return model


# Loss Function 

def masked_mse(y_true, y_pred):
    """
    Calculates Mean Squared Error ignoring NaN values in y_true.
    """
    # Ensure y_true is float32, as NaNs are usually floats
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)

    # Create a mask to ignore NaNs in y_true
    mask = tf.math.is_finite(y_true)
    # Calculate squared error only for non-NaN values

    squared_error = tf.square(tf.where(mask, (y_pred - y_true) ,0.0))

    # Calculate the number of non-NaN elements
    num_valid = tf.reduce_sum(mask)

    # Calculate the sum of squared errors over valid elements
    sum_squared_error = tf.reduce_sum(squared_error)

    # Calculate the mean squared error, avoiding division by zero
    # Add a small epsilon for numerical stability if num_valid could be zero
    mean_error = sum_squared_error / tf.maximum(num_valid, 1e-9)

    return mean_error

def weighted_mse(y_true, y_pred):
    """
    Calculates Mean Squared Error with weights.

    """
    # weights between 0 to 1 based on max precip rate of 5 mm/hr 
    weights = tf.where(y_true > 0, 1.0, 0.0) # 1 for non-zero values, 0 for zero values

    #compute the squared error 
    squared_error = tf.square(y_pred - y_true) 

    # calculate the mean error 
    mean_error = tf.reduce_mean(squared_error) 

    return mean_error

def combined_loss(y_true, y_pred):
    """
    Custom loss function that combines Classification and Regression losses. 

    loss function that penalizes:
    - Predicting rain when there is none
    - Predicting no rain when there is
    - Still allows MSE for other values 

    """

    y_true = tf.squeeze(y_true)
    y_pred = tf.squeeze(y_pred)

    # Boolean masks for classification-style loss 
    true_zero = tf.equal(y_true, 0.0)
    pred_zero = tf.equal(y_pred, 0.0)

    # Classification-style weight matrix
    # Higher penalty when prediction contradicts ground truth zeros
    weight = tf.where(tf.logical_and(true_zero, tf.logical_not(pred_zero)), 2.0, 0.0)
    weight = tf.where(tf.logical_and(tf.logical_not(true_zero), pred_zero), 2.0, weight)

    # Weighted regression loss (MSE)
    # Converted to added so that classification error has constant effect on the loss 
    combined_loss = tf.reduce_mean(weight * tf.square(y_pred - y_true))

    return combined_loss

# Execute

def save_load_check(model): 

    print('Testing model save and load functionality ...')
    model.save(f'{args.model_name}.keras')

    print('Loading the model...')
    model = keras.models.load_model(f'{args.model_name}.keras')
    
    print('Save Load check complete ...')

    return model 

def execute_exp(args): 
    '''
    This function executes the experiment. 
    It loads the data, trains the model and evaluates the model. 
    '''
    # Load the data

    # data = get_all_Stations(args)    
    # print('Data loaded successfully')

    # data = add_precip_rate(data)     
    # print('Precip rate added successfully')

    # # drop unwanted variables 

    # #data = data.drop_vars(['time', 'reflectivity', 'precip', 'precip_max_intensity', 'precip_total'])
    # data = data.drop_vars(['time', 'reflectivity'])
    # # build tf dataset from the data 
    # tf_dataset, mask = build_tf_dataset(data) 


    ## save the tf_dataset as a test set 
    # tf_dataset.save(f'{args.station_list}.tf_dataset')
    # # Check if the data is loaded correctly
    # for x,y in data.take(1): 
    #     print(x[0].shape)
    #     print(x[1].shape) 
    #     print(y.shape)

    dataset_loader = DatasetLoader(args) 
    tf_dataset = dataset_loader.load_dataset() 

    # inference_dataset is all_data including 0's 
    inference_dataset = tf_dataset 

    # all non zeros in tf_dataset and zeros in zero_dataset 
    tf_dataset = tf_dataset.filter(filter_nonzero_y) 
    zero_dataset = inference_dataset.filter(filter_zero_y)

    # take some samples of zeros from the zero_dataset 
    zero_dataset = zero_dataset.shuffle(buffer_size=10000)

    zero_dataset_sample = zero_dataset.take(1500) 

    #combine the two datasets 
    tf_dataset = tf_dataset.concatenate(zero_dataset_sample) 
    print('Filtered the dataset successfully')

    tf_dataset =tf_dataset.shuffle(buffer_size=10000)
    #split the data into train, validation and test sets to avoid multiple data iterations.
    length = 0
    for _ in tf_dataset:
        length += 1

    print(f'Length of filtered and Concatenated dataset: {length}')

    # Split in xarray/pandas? 
    train_data = tf_dataset.take(int(length*0.6)) 
    val_data = tf_dataset.skip(int(length*0.6)).take(int(length*0.2))    
    test_data = tf_dataset.skip(int(length*0.8))

    # print('Train data:', len(train_data))
    # print('Validation data:', len(val_data))
    # print('Test data:', len(test_data))


    print('Data split successfully')
    
    # Build the model
    print('Building the model...')
    for x,y in train_data.take(1): 
        model = build_model(args, x)
    print('Model built successfully')

    #compile the model 
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=args.learning_rate, clipnorm=0.1),  
                  # loss=args.loss, 
                  loss= 'mse',   
                  metrics=[tf.keras.metrics.RootMeanSquaredError()])
    print('Model compiled successfully')

    print(model.summary())


    # Training Data add shuffle and batch  
    train_data = train_data.shuffle(buffer_size=1000).batch(args.batch_size).repeat() 
    val_data = val_data.batch(args.batch_size) 

    # A look at the DATA 
    for x,y in train_data.take(1): 
        print(x[0].shape)
        print(x[1].shape)
        print(y.shape) 

    # Add early stopping 
    early_stopping = tf.keras.callbacks.EarlyStopping(monitor='val_loss', mode = 'min', patience=args.patience, restore_best_weights=True) 

    # Train the model
    history = model.fit(train_data,
                        validation_data=val_data,
                        epochs=args.num_epochs, 
                        batch_size=args.batch_size, 
                        steps_per_epoch=args.steps_per_epoch, 
                        validation_steps=100,
                        shuffle=True,
                        verbose=1,
                        callbacks=[early_stopping, 
                                    WandbMetricsLogger(), 
                                    # WandbModelCheckpoint("models"),
                                    ]) 
    print('Model trained successfully')
    
    history_df = pd.DataFrame(history.history)
    
    save_load_check(model)

    # Save the model and history 
    if args.save_model:
        try:
            # Save the model 
            model.save(os.path.join(args.model_path, args.model_name, f'{args.model_name}_{args.experiment_number}.keras'))
            print('Model saved successfully')
            
            # Save the history
            history_df.to_csv(os.path.join(args.model_path, args.model_name, f'{args.model_name}_{args.experiment_number}_history.csv'), index=False)
            print('History saved successfully')
        except Exception as e:
            print(f"Error saving model or history: {e}")
            print('Model or history not saved, continuing with the experiment Inference')  
            pass 

    # # Save the model weights
    # model.save_weights(os.path.join(args.model_path, args.model_name, 'model1.weights.h5'))
    # print('Model weights saved successfully')

    # Save the history
    
    
    # test_data should be batched as well 
    test_data = test_data.batch(args.batch_size)

    # Evaluate the model
    loss, rmse = model.evaluate(test_data, verbose=1)
    print('Model evaluated successfully')
    print('Loss:', loss)
    print('RMSE:', rmse)

    # Make plots 

    # sample some examples from the inference dataset 
    # inference_dataset = inference_dataset.take(1000)
    

    # prepare data for a temporal plot                                                                      
    model_predictions = model.predict(inference_dataset.batch(args.batch_size)) 
    print(model_predictions.shape) 
    actual_data = inference_dataset.map(lambda x, y: y) 
    actual_data = np.array(list(actual_data)) 
    #replace negative precip_rate with 0 
    actual_data = np.where(actual_data < 0, 0, actual_data) 
    print(actual_data.shape) 

    # Convert data to 1D array 
    model_predictions = model_predictions.flatten() 
    actual_data = actual_data.flatten() 

    # build a dataframe with actual and predicted data 
    pd.DataFrame(np.column_stack((actual_data, model_predictions)), columns=['Actual', 'Predicted']).to_csv(f'predictions/TR_{args.experiment_number}.csv', index=False)
    print('Dataframe saved successfully')  

    # plot the data 
    temporal_plot(actual_data, model_predictions) 

    # load test inference dataset 
    test_data = tf.data.Dataset.load('DUAN.tf_dataset')

    test_data = test_data.batch(args.batch_size)     
    model_predictions = model.predict(test_data)
    print(model_predictions.shape)
    actual_data = test_data.map(lambda x, y: y)
    actual_data = np.array(list(actual_data))
    #replace negative precip_rate with 0
    actual_data = np.where(actual_data < 0, 0, actual_data)
    print(actual_data.shape)

    # Convert data to 1D array
    model_predictions = model_predictions.flatten()
    actual_data = actual_data.flatten()
    # build a dataframe with actual and predicted data
    pd.DataFrame(np.column_stack((actual_data, model_predictions)), columns=['Actual', 'Predicted']).to_csv(f'predictions/DUAN_{args.experiment_number}.csv', index=False)
    print('Dataframe saved successfully')
    # plot the data
    temporal_plot(actual_data, model_predictions, test=True) 
    # save the model predictions
    return None 

# Inference/ Vizualization 

def temporal_plot(data, model_predictions, test=False): 
    '''
    This function plots the data and the model predictions. 
    It is used to visualize the results of the model. 
    '''
    if not test: 
        plt.figure(figsize=(10, 6)) 
        plt.title('Model Estimations vs Observed Data (Train Data)') 
        plt.xlabel('Time') 
        plt.ylabel('Precip Rate') 
        plt.plot(data, label='Observed Data') 
        plt.plot(model_predictions, label='Model Estimates', alpha = 0.75)
        plt.legend() 
        fig = plt.gcf() 

        # upload the plot to wandb 
        try:
            wandb.log({"model_predictions": wandb.Image(fig)}) 
        except:
            plt.savefig('model_predictions.png') 
            wandb.log({"model_predictions": wandb.Image('model_predictions.png')})

        plt.close()
        print('Plots saved to wandb successfully') 

    else: 
        plt.figure(figsize=(10, 6)) 
        plt.title('Model Estimations vs Observed Data (Test Data)') 
        plt.xlabel('Time') 
        plt.ylabel('Precip Rate') 
        plt.plot(data, label='Observed Data') 
        plt.plot(model_predictions, label='Model Estimates', alpha = 0.75)
        plt.legend() 
        fig = plt.gcf() 

        # upload the plot to wandb 
        try:
            wandb.log({"model_predictions_test": wandb.Image(fig)}) 
        except:
            plt.savefig('model_predictions_test.png') 
            wandb.log({"model_predictions": wandb.Image('model_predictions_test.png')})

        plt.close()
        print('Plots saved to wandb successfully') 

    return None


# Program execution starts here 
if __name__ == "__main__":
    '''
    Program execution starts here.
    '''
    
    # Create the parser for the command line arguments. 
    args = create_parser() 
    
    # Check the arguments to make sure they are correct and make changes if necessary. 
    args = check_args(args)
    print(args)
    
    
    #Initialize Weights and Biases 
    run_name = build_run_name(args)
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
    
    if not args.nogo:
        # Run the model
        
        print('Executing...')
        execute_exp(args)
    
    run.finish()
    