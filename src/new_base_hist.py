import argparse
from math import e
import os 
import datetime 
from matplotlib.pylab import norm
import xarray as xr
import numpy as np 
import tensorflow as tf
import keras 
import wandb

from utils.utils import FractionOfVarianceAccountedFor as FVAF 

def jupyter_args():
    
    args = argparse.Namespace()
    
    args.radar_path = '/home/vishnupk/ai2es/vishnupk/mesonet/radar_images/'
    args.mesonet_path = '/home/vishnupk/ai2es/vishnupk/mesonet/radar/'
    args.radiometer_path = '/home/vishnupk/ai2es/vishnupk/mesonet/radiometer/'
    
    args.start_time = '2018-01-01 00:00:00'
    args.end_time = '2022-01-01 00:00:00'
    args.station = 'BRON'
    
    args.cache_path = None
    args.cache = False
    
    
    return args

def create_parser():
    '''
    @param: None
    @return: parser object
    
    This function creates a parser object that will be used to parse the arguments from the txt file. 
    
    For this project, we have 3 data sources and We need paths for all 3 data sources: 
    --radar_path: path to the raw radar data 
    --mesonet_path: path to the mesonet data 
    --radiometer_path: path to the radiometer data 
    
    Start and end time for the data sources, it will help us run multiyear data processing:  
    --start_time: start time for the data 
    --end_time: end time for the data 
    --station: station name for the mesonet data (Currently we are able to process data for one station only) 
    
    Cache paths for the processed data: 
    --cache_path: path to the cache directory where your cache files will be saved (Both read and write will be the same path)
    --cache: Use cache for the processed data (True/False) 
    
    '''
    
    parser = argparse.ArgumentParser(description='Process arguments from txt file', fromfile_prefix_chars='@') 
    
    
    # Paths for data sources and saving paths 
    parser.add_argument('--radar_path', type=str, default='/home/vishnupk/ai2es/vishnupk/mesonet/radar_images/', help='Path to the raw radar data')
    parser.add_argument('--mesonet_path', type=str, default='/home/vishnupk/ai2es/vishnupk/mesonet/radar/', help='Path to the mesonet data')
    parser.add_argument('--radiometer_path', type=str, default='/home/vishnupk/ai2es/vishnupk/mesonet/radiometer/', help='Path to the radiometer data')
    
    # Data parameters and time frames for the data sources  
    # try to provide the end time as the end of year like 2021-12-31 23:59:59 instead of 2022-01-01 00:00:00.
    # this simplifies the data processing and avoids additional search for the data.     
    parser.add_argument('--start_time', type=str, default='2018-01-01 00:00:00', help='Start time for the data Format: YYYY-MM-DD HH:MM:SS') 
    parser.add_argument('--end_time', type=str, default='2022-01-01 00:00:00', help='End time for the data Format: YYYY-MM-DD HH:MM:SS') 
    parser.add_argument('--station', type=str, default='BRON', help='Station name for the mesonet data')
    
    # Cache paths for the processed data 
    # TODO: Add cache to the code 
    parser.add_argument('--tf_dataset_path', type=str, default='/scratch/vishnupk/datasets/new/Bron_2018_02_weighted_1', help='Path to the tf dataset')
    #parser.add_argument('--tf_dataset_path', type=str, default=None, help='Path to the tf dataset')
    parser.add_argument('--cache_path', type=str, default=None,  help='Path to the cache directory') 
    parser.add_argument('--cache', type=bool, default=False, help='Use cache for the processed data')
    parser.add_argument('--batch_size', type=int, default=1024, help='Batch size for the model')
    
    # Add a flag to skip the model execution 
    parser.add_argument('--nogo', action='store_true', help='Skip the model execution and just test the GPU setup') 
     
    # Execution parameters for the model 
    parser.add_argument('--epochs', type=int, default=10000, help='Number of epochs for the model') 
    parser.add_argument('--steps_per_epoch', type=int, default=100, help='Number of steps per epoch') 
    parser.add_argument('--patience', type=int, default=50, help='Patience for the early stopping') 
    parser.add_argument('--lrate', type=float, default=0.0001, help='Learning rate for the model')
    parser.add_argument('--lr_decay', type=float, default=0.95, help='Learning rate decay for the model')
    parser.add_argument('--clipnorm', type=float, default=0.1, help='Clipnorm for the model')
    return parser.parse_args()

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

def normalize_data(data):
    '''
    @param: data: xarray datarray
    @return: normalized data
    
    This function normalizes the data using the mean and standard deviation of the data. 
    '''
    
    min_data = np.nanmin(data)
    max_data = np.nanmax(data)
    
    return (data - min_data) / (max_data - min_data + 0.00000001)

def get_weights(data): 
    '''
    @param: data: data for which we need to get the weights 
    @return: weights 
    
    This function calculates the weights for the data. 
    Assign higher weights to the data points where the precipitation rate is higher.  
    '''
    # set max of the data to 5 
    data = np.where(data > 5, 5, data) 
    
    # set min of the data to 0 
    data = np.where(data < 0, 0.001, data) 
    
    # set the weights for the data 
    
    # this will set min to 0 and max to 1 
    weights = 0.2 * data  
    
    return weights

### Data Loading and Preprocessing functions ### 

def load_mesonet_data():
    '''
    @param: args: parser object that contains the paths to the data sources 
    @return: mesonet_data 
    
    This function loads the mesonet data from the path provided in the parser object.  
    it handles data loading for multiple years and multiple files.  
    '''
    start_time = datetime.datetime.strptime(args.start_time, '%Y-%m-%d %H:%M:%S') 
    end_time = datetime.datetime.strptime(args.end_time, '%Y-%m-%d %H:%M:%S') 

    datasets = [] 
    for year in range(start_time.year, end_time.year):
        datasets.append(f'{args.mesonet_path}{year}/radar_{args.station}.nc')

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

def load_radiometer_data(): 
    '''
    @param: args: parser object that contains the paths to the data sources 
    @return: radiometer_data 
    
    This function loads the radiometer data from the path provided in the parser object.  
    it handles data loading for multiple years and multiple files.  
    '''
    
    start_time = datetime.datetime.strptime(args.start_time, '%Y-%m-%d %H:%M:%S')
    end_time = datetime.datetime.strptime(args.end_time, '%Y-%m-%d %H:%M:%S')
    
    datasets = []
    for year in range(start_time.year, end_time.year):
        datasets.append(f'{args.radiometer_path}{year}/PROF_{args.station}.nc')
    
    if datasets == []:
        datasets.append(f'{args.radiometer_path}{start_time.year}/PROF_{args.station}.nc')
    
    # check if all paths are valid, else remove them
    for path in datasets:
        if not check_path_for_xr(path):
            print(f'File Error: No data for {path} from datasets, removing it')
            datasets.remove(path)
    
    if len(datasets) == 0:
        print('No data found')
    elif len(datasets) == 1:
        radiometer_data = xr.open_dataset(datasets[0])
    else:
        radiometer_data = xr.open_mfdataset(datasets, combine='by_coords')
        
    # Time slice the data
    radiometer_data = radiometer_data.sel(time=slice(start_time, end_time))
    
    return radiometer_data

def get_radiometer_liquid(all_data, time):
    '''
    @param: all_data: xarray dataset that contains all the radiometer data
    @param: time: time slice for which we need the liquid data
    @return: data: liquid data for the time slice
    
    This function gets the liquid data from the radiometer data that is nearest to the time slice and returns the liquid data.
     
    '''
    
    # get the liquid data from the radiometer data that is nearest to the time slice 
    data = all_data.liquid.sel(time = time, method='nearest')
    
    # Dropping these variables allows us to merge the data with mesonet data 
    data = data.drop_vars('time')
    data = data.drop_vars('station')
    
    
    return data

def get_radar_data_from_filename(filenames):
    
    # For the case where adding radiometer data to the 
    # mesonet data increases the dimensionality of the data. 
    
    radar_data = [] 
    
    for filename in filenames:
        print(filename)
        # print(filename.shape)

        filename = str(filename)
        filename = filename.split('/')[-1]
        if filename.endswith(']'):
            filename = filename.split("'")[0]
            
        print(filename)
        date = filename.split('_')[0][4:]

        # Temporary code to load the radar data from the filename
        # TODO: use argparser for the base directory and station name. 
        base_dir = '/home/vishnupk/ai2es/vishnupk/mesonet/radar_images/'
        station = 'BRON'
        built_path = base_dir + station + '/' + date[0:4] + '/' +date[4:6] + '/' + date[6:]+ '/' + filename + '.npy'
        # Assuming radar_data is obtained from the filename
        try:
            data = np.load(built_path)
            
            # replace all nans with 0 
            data = np.nan_to_num(data) 
        
        except FileNotFoundError:
            print(f'File not found: {built_path}')
            data = np.zeros((16, 16, 28)) 
        
        # Append radar data to form an array of size (n, 16, 16, 28) 
        # n is number of files 

        radar_data.append(data) 
            

    
    # radar_data = np.expand_dims(radar_data, axis=0)
    # print(type(radar_data))
    print(len(radar_data))
        
    radar_data = np.array(radar_data)    
    
    radar_data = xr.DataArray(radar_data, dims=['time_5M', 'dim_y', 'dim_x', 'elevations']) 
    # return radar_data as one value  
    return radar_data   

# TODO: Add load from cache to the code. 
def load_from_cache():
    
    return None 

def load_from_memory(path): 
    '''
    @param: path: path to the dataset 
    @return: tf_dataset
    
    This function loads the dataset from the path provided. 
    
    '''
    return tf.data.Dataset.load(path)

def load_data():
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
    mesonet_data = load_mesonet_data()
    
    # Add Time Encoding to the mesonet data 
    mesonet_data = mesonet_data.assign(sin_time_of_day = np.sin(2*np.pi*mesonet_data.time_5M.dt.hour/24))
    mesonet_data = mesonet_data.assign(cos_time_of_day = np.cos(2*np.pi*mesonet_data.time_5M.dt.hour/24)) 
    mesonet_data = mesonet_data.assign(sin_day_of_year = np.sin(2*np.pi*mesonet_data.time_5M.dt.dayofyear/365)) 
    mesonet_data = mesonet_data.assign(cos_day_of_year = np.cos(2*np.pi*mesonet_data.time_5M.dt.dayofyear/365))
    
    # Load the radiometer data, this data is independent but we will merge the data with mesonet data to have even time slices. 
    radiometer_data = load_radiometer_data()
    
    # Merge Mesonet and Radiometer data 
    liquid_data = get_radiometer_liquid(radiometer_data, mesonet_data.time_5M) 
    
    # Add the liquid data to the mesonet data 
    mesonet_data = mesonet_data.assign(liquid = liquid_data) 
    
    return mesonet_data

def preprocess_mesonet_data(data: xr.Dataset) -> xr.Dataset:
    '''
    @param: data: mesonet data (xarray dataset)
    @return: preprocessed data
    
    This function preprocesses the mesonet data.  
    1.It calculates the precipitation rate from the cummulative precipitation data.
    Precipitation rate is calculated as the difference in precipitation over time. 
    
    2. clear the data where precipitation rate is 0 
    As our model is only interested in the cases where there is precipitation. 
    
    3. Remove all nan examples from the radiometer data 
    if radiometer data is all nans, we have no use for that data. 
    
    '''
    
    # 1. Calculate the precipitation rate 
    temp_data = data.precip.diff('time_5M', label='lower')
    temp_data = temp_data.fillna(0)
    temp_data = temp_data.where(temp_data > 0, 0)
    data = data.assign(precip_rate = temp_data)
    
    # 2. Select only the cases with precipitation rate > 0 
    condition = data.precip_rate > 0.0001
    condition = condition.compute()
    data = data.where(condition, drop= True)  
    
    # 3. if nan in new_mesonet_data.liquid remove those examples 

    # check for all nan conditions in radiometer drop them 
    condition = data.liquid.isnull()
    
    # A little hack to remove all nan examples from the radiometer data as 
    # some bad examples had nan values only for indices around 30.
    condition = condition[:,30]
    
    # To compute the condition we need to expand the dimension of the condition and 
    # set it to the same dimension as the data. 
    condition = np.expand_dims(condition, axis=1)
    condition = np.tile(condition, (1, 173))
    # Hopefully its fast enough to keep up with dask. 
    # Haven't seen any performance drop for about 180k ecamples. 
    condition = xr.DataArray(condition, dims=['time_5M', 'range']) 
    condition.compute()
    
    # Drop the nan examples fomr the data
    data = data.where(~condition, drop=True) 
    
    return data 

def add_radiometer_data(data : xr.Dataset) -> xr.Dataset:
    '''
    @param: data: mesonet data (xarray dataset)
    @return: data with radiometer data added
    
    This function adds the radiometer data to the mesonet data. 
    
    1. Load the radiometer data 
    2. Merge the radiometer data with the mesonet data (time-wise).
    3. add the radiometer data as a new variable to the mesonet data (liquid).  
    
    '''
    
    start_time = datetime.datetime.strptime(args.start_time, '%Y-%m-%d %H:%M:%S') 
    end_time = datetime.datetime.strptime(args.end_time, '%Y-%m-%d %H:%M:%S') 

    datasets = [] 
    for year in range(start_time.year, end_time.year):
        datasets.append(f'{args.radiometer_path}{year}/PROF_{args.station}.nc')

    # check if all paths are valid, else remove them 
    for path in datasets: 
        if not check_path_for_xr(path): 
            print(f'File Error: No data for {path} from datasets, removing it')
            print("incomplete data as compared to mesonet data Skipping Radiometer data...")  
            datasets.remove(path)
            return data 
    
    if len(datasets) == 0:  
        print('No data found')
    elif len(datasets) == 1: 
        radiometer_data = xr.open_dataset(datasets[0])
    else:
        radiometer_data = xr.open_mfdataset(datasets, combine='by_coords')
    
    return radiometer_data 

def build_tf_dataset(data: xr.Dataset):
    '''
    @param: data: mesonet data (xarray dataset)
    @return: tf_dataset 
    
    This function builds a tf example from the mesonet data. 
    
    There are several things we need to do to build a tf example: 
    1. Select the features that will be used for training the model. 
    2. Normalize the features 
    3. Create tf dataset from the normalized features  
    
    # TODO: use xbatcher to create dataset as it will store the metadata.  
    
    '''
    #############
    ## Taken care of this in the preprocess function. 
    # # Remove data with all nan values in liquid 
    # condition = data.liquid.isnull()
    # condition = ~ condition
    # condition = condition.compute()
    # data = data.where(condition, drop=True) 
    #############
    ##  Get the data from the dataset. 
    
    # we are taking the mean of the data along the range axis
    # as the value will be repeated for all the ranges.  
    ground_truth = np.mean(data.precip_rate.values, axis=1) 
    radiometer = load_radiometer_data() 
    radiometer_data = get_all_radiometer_data(radiometer, data.time_5M) 
    reflects = xr.DataArray(data.reflectivity.values[:,0], dims=['time_5M'])
    radar_data = xr.apply_ufunc(get_radar_data_from_filename, reflects, input_core_dims=[['time_5M']],output_core_dims=[['time_5M','dim_y', 'dim_x', 'elevations']], vectorize=True, dask='parallelized')
    
    # Normalize the data 
    # currently normalizing the data is normalizing across all axis
    # radiometer_data = normalize_data(radiometer_data) 
    
    radiometer_data = radiometer_data.to_dataarray() 
    radiometer_data = radiometer_data.transpose('time_5M', 'variable', 'range')
    radio_min = radiometer_data.min(dim='time_5M').values 
    radio_max = radiometer_data.max(dim='time_5M').values 
    radiometer_data = (radiometer_data - radio_min) / (radio_max - radio_min + 0.00000001) 
    radiometer_data = np.nan_to_num(radiometer_data.values) 
    radiometer_data = tf.convert_to_tensor(radiometer_data)  
    
    rad_data = normalize_data(radar_data.values) 
    # data = data.drop_vars(['liquid', 'precip_rate', 'time_5M', 'station', 'time', 'precip_total', 'precip', 'precip_max_intensity'])
    
    meso_features = ['elev', 'tair', 'ta9m', 'tslo', 'relh', 'srad', 
            'pres', 'wspd_sonic', 'wmax_sonic', 'wssd_sonic', 'wdir_sonic',
            'wdsd_sonic', 'wspd_prop', 'wmax_prop', 'wssd_prop', 'wdir_prop',
            'wdsd_prop', 'wspd_merge', 'wmax_merge', 'wssd_merge', 'wdir_merge',
            'wdsd_merge', 'snow_depth', 'sin_time_of_day','cos_time_of_day', 'sin_day_of_year', 'cos_day_of_year']
    
    
    # Filter mesonet features and convert to tensor 
    mesonet_data = data[meso_features]
    # mesonet_data = mesonet_data[meso_features] 
    mesonet_data = mesonet_data.to_dataarray()
    mesonet_data = mesonet_data.transpose('time_5M', 'variable', 'range')
    # Normalize mesonet data 
    meso_min = mesonet_data.min(dim='time_5M').values 
    meso_max = mesonet_data.max(dim='time_5M').values 
    mesonet_data = (mesonet_data - meso_min) / (meso_max - meso_min + 0.00000001) 
    mesonet_data = np.nan_to_num(mesonet_data.values) 
    mesonet_data = tf.convert_to_tensor(mesonet_data)  
    
    # Convert all the data to tensor 
    ground_truth = tf.convert_to_tensor(ground_truth) 
    radiometer_data = tf.convert_to_tensor(radiometer_data) 
    rad_data = tf.convert_to_tensor(rad_data) 
    
    weights = get_weights(ground_truth) 
    
    tf_dataset = tf.data.Dataset.from_tensor_slices(((mesonet_data, radiometer_data, rad_data), ground_truth, weights))
    
    return tf_dataset

def get_all_radiometer_data(all_data, time):
    '''
    @param: all_data: xarray dataset that contains all the radiometer data
    @param: time: time slice for which we need the liquid data
    @return: data: liquid data for the time slice
    
    This function gets the liquid data from the radiometer data that is nearest to the time slice and returns the liquid data.
     
    '''
    
    # get the liquid data from the radiometer data that is nearest to the time slice 
    data = all_data.sel(time = time, method='nearest')
    
    # Dropping these variables allows us to merge the data with mesonet data 
    data = data.drop_vars('time')
    data = data.drop_vars('station')
    
    print(data)
    
    return data

### Data Splitting Functions ### 

def split_data(data):
    '''
    This function will split the data into training and testing sets. 
    '''
    # Split the data into training and testing sets. 
    
    # data = data.shuffle(buffer_size=100)
    
    train = data.take(int(0.7*len(data)))
    val = data.skip(int(0.7*len(data))).take(int(0.15*len(data))) 
    test = data.skip(int(0.85*len(data))) 
    
    train = train.shuffle(buffer_size=1000, reshuffle_each_iteration=True).repeat().batch(args.batch_size)
    val = val.batch(args.batch_size)
    return train, val, test

### Model Building Functions ### 

def build_model(example):
    
    mesonet_shape = example[0][0].shape 
    radiometer_shape = example[0][1].shape 
    radar_shape = example[0][2].shape 
    
    print (mesonet_shape, radiometer_shape, radar_shape)
    
    # kernel_regularizer
    kernel = keras.regularizers.l2(0.001) 
    
    
    # input layers 
    mesonet_input = keras.layers.Input(shape=mesonet_shape, name='mesonet_input') 
    radiometer_input = keras.layers.Input(shape=radiometer_shape, name='radiometer_input') 
    radar_input = keras.layers.Input(shape=radar_shape, name='radar_input') 
    
    # Mesonet model
    mesonet = keras.layers.Conv1D(32, 3, activation='elu', kernel_regularizer=kernel, padding = 'same')(mesonet_input)
    mesonet = keras.layers.MaxPooling1D(2)(mesonet) 
    mesonet = keras.layers.Dropout(0.5)(mesonet)
    
    mesonet = keras.layers.Conv1D(128, 3, activation='elu', kernel_regularizer=kernel, padding = 'same')(mesonet) 
    mesonet = keras.layers.MaxPooling1D(2)(mesonet) 
    mesonet = keras.layers.Dropout(0.5)(mesonet)
    
    # mesonet = keras.layers.Conv1D(128, 3, activation='elu', kernel_regularizer=kernel, padding = 'same')(mesonet) 
    # mesonet = keras.layers.MaxPooling1D(2)(mesonet) 
    # mesonet = keras.layers.Dropout(0.5)(mesonet) 
    
    mesonet = keras.layers.Flatten()(mesonet) 
    
    # radiometer model 
    radiometer = keras.layers.Conv2D(32, (3,3), activation='elu', kernel_regularizer=kernel, padding = 'same')(radiometer_input) 
    radiometer = keras.layers.MaxPooling2D(2)(radiometer) 
    radiometer = keras.layers.SpatialDropout2D(0.2)(radiometer) 
    
    radiometer = keras.layers.Conv2D(128, (3,3), activation='elu', kernel_regularizer=kernel, padding = 'same')(radiometer) 
    radiometer = keras.layers.MaxPooling2D(2)(radiometer) 
    radiometer = keras.layers.SpatialDropout2D(0.2)(radiometer) 
    
    # radiometer = keras.layers.Conv2D(128, (3,3), activation='elu', kernel_regularizer=kernel, padding = 'same')(radiometer) 
    # radiometer = keras.layers.MaxPooling2D(2)(radiometer) 
    # radiometer = keras.layers.SpatialDropout2D(0.2)(radiometer) 
    
    radiometer = keras.layers.Flatten()(radiometer) 
    
    # radar model 
    radar = keras.layers.Conv3D(32, (3,3,3), activation='elu', kernel_regularizer=kernel, padding = 'same')(radar_input)
    radar = keras.layers.MaxPooling3D(2)(radar) 
    radar = keras.layers.SpatialDropout3D(0.2)(radar) 
    
    radar = keras.layers.Conv3D(128, (3,3,3), activation='elu', kernel_regularizer=kernel, padding = 'same')(radar) 
    radar = keras.layers.MaxPooling3D(2)(radar) 
    radar = keras.layers.SpatialDropout3D(0.2)(radar) 
    
    # radar = keras.layers.Conv3D(128, (3,3,3), activation='elu', kernel_regularizer=kernel, padding = 'same')(radar) 
    # radar = keras.layers.MaxPooling3D(2)(radar) 
    # radar = keras.layers.SpatialDropout3D(0.2)(radar) 
    
    radar = keras.layers.Flatten()(radar) 
    
    # Concatenate the models 
    combined = keras.layers.concatenate([mesonet, radiometer, radar]) 
    
    
    # Dense layers 
    combined = keras.layers.Dense(32, activation='elu')(combined) 
    combined = keras.layers.Dropout(0.2)(combined) 
    combined = keras.layers.Dense(64, activation='elu')(combined) 
    combined = keras.layers.Dropout(0.2)(combined) 
    combined = keras.layers.Dense(128, activation='elu')(combined) 
    combined = keras.layers.Dropout(0.2)(combined) 
    
    # Output layer 
    output = keras.layers.Dense(1, activation='elu')(combined) 
    
    #elu + 1 is used as the output is precipitation rate and it cannot be negative. 
    output = output + 1 
    
    model = keras.Model(inputs=[mesonet_input, radiometer_input, radar_input], outputs=output) 
    
    # Learning rate scheduler 
    learning_rate_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
    initial_learning_rate=args.lrate,
    decay_steps=1000,
    decay_rate=args.lr_decay,
    )
    
        # Compile the model 
    opt = keras.optimizers.Adam(learning_rate = learning_rate_schedule, clipnorm=args.clipnorm)
    model.compile(optimizer=opt, loss= 'mse', metrics=[keras.metrics.RootMeanSquaredError(), keras.metrics.MeanAbsoluteError()])  
    
    return model 

### Experiment Execution Functions ###

def execute_exp():   
    # Filter the data where precipitation rate is 0 
    # mesonet_data = mesonet_data.where(mesonet_data.precip_rate > 0)
    # mesonet_data = mesonet_data.fillna(0)
    
    # Build tensorflow dataset 
    if args.tf_dataset_path is None:
            # Load the mesonet data. xarray dataset small enough to fit in memory.
        # as xarray uses dask implementation to handle large datasets and is very quick.  
        mesonet_data = load_data() 
        
        # Preprocess the data 
        mesonet_data = preprocess_mesonet_data(mesonet_data)
        
        # Build the tf dataset 
        ds = build_tf_dataset(mesonet_data) 
        
        # Save the dataset to the path 
        # TODO: Save dataset to custom path. 
        ds.save('/ourdisk/hpc/ai2es/vishnupk/dataset/Bron_tf_dataset_weighted') 
        
    else:
        ds = load_from_memory(args.tf_dataset_path) 
    

    # Build a model based on the shape of input data 
    for example in ds.take(1):
        model = build_model(example) 
    
    # Plot the model 
    keras.utils.plot_model(model,to_file='model_plot.png', show_shapes=True, show_layer_names=True, expand_nested=False)
    # Log the models to Wandb 
    wandb.log({'model_graph': wandb.Image('model_plot.png')})
    
    print(model.summary())
    
    # Split the data into training and testing sets 
    train_ds, val_ds, test_ds = split_data(ds) 
    
    # Run the model
    print('Running the model...')
    
    train_ds = train_ds.prefetch(buffer_size=tf.data.experimental.AUTOTUNE)
    val_ds = val_ds.prefetch(buffer_size=tf.data.experimental.AUTOTUNE)
    
    # Train the model 
    model.fit(train_ds, 
              epochs=args.epochs, 
              steps_per_epoch=args.steps_per_epoch,
              verbose=1,
              validation_data=val_ds, 
              callbacks=[keras.callbacks.EarlyStopping(patience=args.patience, restore_best_weights=True),
                         wandb.keras.WandbMetricsLogger(),
                         wandb.keras.WandbModelCheckpoint(filepath='/scratch/vishnupk/wandb/models/radiometer_{epoch:02d}_{val_loss:.2f}.keras',
                                                          monitor='val_loss', verbose=0, mode='min', save_best_only=False)]
    )
    
    # Test the model and plot the results 
    y = list(test_ds.as_numpy_iterator())    
    y = np.array([i[1] for i in y])
    y = np.squeeze(y)
    test_ds = test_ds.batch(1)
    predictions = model.predict(test_ds) 
    predictions = np.squeeze(predictions)
    print(predictions.shape)
    eval = model.evaluate(test_ds)
    print(eval)
    
    # save the model 
    model.save('/scratch/vishnupk/models/test_model_1.keras')
    model.save('/scratch/vishnupk/models/test_model_1.h5') 
    
    
    ds = ds.batch(1)
    all_preds = model.predict(ds)
    all_preds = np.squeeze(all_preds) 
    
    y_all = list(ds.as_numpy_iterator())
    y_all = np.array([i[1] for i in y_all])
    y_all = np.squeeze(y_all) 

    create_scatter_plot(y_all, all_preds, all = True) 
    create_scatter_plot(y, predictions)                                    
    
    # fvaf_train = 1 - np.sum((y_all - all_preds)**2) / (np.sum((y_all - np.mean(y_all))**2)) 
    # fvaf_test = 1 - np.sum((y - predictions)**2) / (np.sum((y - np.mean(y))**2))
    
    # compute FVAF 
    fvaf_train = FVAF(1)
    fvaf_train.update_state(y_all, all_preds) 
    
    fvaf_test = FVAF(1) 
    fvaf_test.update_state(y, predictions) 
    
    wandb.log({'FVAF': fvaf_train.result()})
    wandb.log({'FVAF Test': fvaf_test.result()}) 
    print('FVAF Train:', fvaf_train.result())
    print('FVAF Test:', fvaf_test.result()) 
    
    print('Test Evaluation Completed...')
    
    # Bring in the index file for temporal plot 
    indexes = mesonet_data.time_5M.values 
    
    create_temporal_plot(indexes, y_all, all_preds)
    
    
    return None 

### Plotting Functions ### 

def create_scatter_plot(actual, predicted, all = False): 
    '''
    This function will create a scatter plot of the actual vs the predicted values. 
    '''
    import matplotlib.pyplot as plt
    print('Creating Scatter Plot...')
    print(actual.shape, predicted.shape)
    if actual.shape[0] != predicted.shape[0]: 
        print('Actual and Predicted values do not have the same shape.')
        return None
    
    x = np.linspace(0, 8, 8)
    
    plt.figure(figsize=(10,10))
    plt.scatter(actual, predicted, alpha=0.5) 
    plt.plot(x, x, color='red', linestyle='--')
    
    # Setting our axes up by the same number
    plt.xlim(0,8)
    plt.ylim(0,8)
    plt.xlabel('Actual Rainfall Rate (mm/hr)') 
    plt.ylabel('Predicted Rainfall Rate (mm/hr)') 
    plt.grid(True) 
    
    if all:
        plt.title('Actual vs Predicted Rainfall Rate (All Data)')
        plt.savefig('actual_vs_predicted_all.png')  
        wandb.log({'Scatter Plot All': wandb.Image('actual_vs_predicted_all.png')}) 
    else:
        plt.title('Actual vs Predicted Rainfall Rate (Test Data)') 
        plt.savefig('actual_vs_predicted.png')
        wandb.log({'Scatter Plot': wandb.Image('actual_vs_predicted.png')})
    
    return None 

def create_temporal_plot(indexes = None, actual = None, predicted = None):
    '''
    @param: indexes: time indexes for the data 
    @param: actual: actual values for the data 
    @param: predicted: predicted values for the data 
    @param: all: flag to indicate if the plot is for all data or test data 
    
    This function creates a temporal plot of the actual vs the predicted values.
    the indexes are the time values for the data. 
    the actual and predicted values are the actual and predicted values for the data.  
    
    '''
    
    import matplotlib.pyplot as plt
    print('Creating Time Series Plot...')
    print(actual.shape, predicted.shape)
    if actual.shape[0] != predicted.shape[0]: 
        print('Actual and Predicted values do not have the same shape.')
        return None
    
    plt.figure(figsize=(10,10))
    if index is not None:
        plt.plot(index, actual, label='Actual', color='blue')
        plt.plot(index, predicted, label='Predicted', color='red')
    else: 
        plt.plot(actual, label='Actual', color='blue')
        plt.plot(predicted, label='Predicted', color='red')
    
    plt.xlabel('Time') 
    plt.ylabel('Rainfall Rate (mm/hr)') 
    plt.title('Actual vs Predicted Rainfall Rate Temporal Plot') 
    plt.grid(True) 
    plt.legend()
    plt.savefig('actual_vs_predicted_time_series.png') 
    wandb.log({'Time Series Plot': wandb.Image('actual_vs_predicted_time_series.png')}) 
    plt.show() 
    return None 

if __name__ == '__main__':
    
    # Make the parser object global so we have access to the arguments in other functions 
    global args 
    args = create_parser()
    
        #Initialize Weights and Biases 
    
    run_name = f'{args.station}_model_test'
    
    print(run_name)
    
    run = wandb.init(project='ZR', 
               entity='ai2es',
               name=run_name, 
               dir='/scratch/vishnupk/wandb', 
               config=args,
               job_type='Test',
               tags=['test']
               )
        
    # use GPU if available 
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
    # Restrict TensorFlow to only use the first GPU
        try:
            tf.config.set_visible_devices(gpus[0], 'GPU')
            logical_gpus = tf.config.list_logical_devices('GPU')
            print(len(gpus), "Physical GPUs,", len(logical_gpus), "Logical GPU")
        except RuntimeError as e:
            # Visible devices must be set before GPUs have been initialized
            print(e)
    
    if not args.nogo:
        # Run the model
        
        print('Executing...')
        execute_exp()
    
    run.finish()
    
