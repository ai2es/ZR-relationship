import argparse
import os 
import datetime 
from matplotlib.pylab import norm
import xarray as xr
import numpy as np 
import tensorflow as tf
import keras 
from utils.utils import *
import wandb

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
    parser.add_argument('--start_time', type=str, default='2020-01-01 00:00:00', help='Start time for the data Format: YYYY-MM-DD HH:MM:SS') 
    parser.add_argument('--end_time', type=str, default='2022-01-01 00:00:00', help='End time for the data Format: YYYY-MM-DD HH:MM:SS') 
    parser.add_argument('--station', type=str, default='BRON', help='Station name for the mesonet data')
    
    # Cache paths for the processed data 
    # TODO: Add cache to the code 
    parser.add_argument('--cache_path', type=str, default=None,  help='Path to the cache directory') 
    parser.add_argument('--cache', type=bool, default=False, help='Use cache for the processed data')
    
    # Add a flag to skip the model execution 
    parser.add_argument('--nogo', action='store_true', help='Skip the model execution and just test the GPU setup') 
     
    
    return parser.parse_args()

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

# TODO: Add load from cache to the code. 
def load_from_cache():
    
    return None 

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
    
    3. Create a new variable to hold time encoding. 
    Sin/cos encoding of time is used to capture the time of the day and year. 
    
    '''
    
    # 1. Calculate the precipitation rate 
    temp_data = data.precip.diff('time_5M', label='lower')
    temp_data = temp_data.fillna(0)
    temp_data = temp_data.where(temp_data > 0, 0)
    data = data.assign(precip_rate = temp_data)
    
    # 2. Select only the cases with precipitation rate > 0 
    condition = data.precip_rate > 0
    condition = condition.compute()
    data = data.where(condition, drop= True)  
    
    
    # 3. Create time encoding 
    data = data.assign(sin_time_of_day = np.sin(2*np.pi*data.time_5M.dt.hour/24))
    data = data.assign(cos_time_of_day = np.cos(2*np.pi*data.time_5M.dt.hour/24)) 
    data = data.assign(sin_day_of_year = np.sin(2*np.pi*data.time_5M.dt.dayofyear/365)) 
    data = data.assign(cos_day_of_year = np.cos(2*np.pi*data.time_5M.dt.dayofyear/365))
    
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
    
    ground_truth = data.precip_rate.values
    # Due to range in the radiometer data, the same data is duplicated across the axis 1.
    ground_truth = ground_truth.mean(axis=1)
    
    # get the radiometer data 
    radiometer_data = data.liquid.values 
    
    
    radar_data = data.reflectivity.values
    
    ## Convert the data to float32 
    # ground_truth = ground_truth.astype(tf.float32) 
    # radiometer_data = radiometer_data.astype(tf.float32) 
    
    # Normalize the data 
    # currently normalizing the data is normalizing across all axis
    radiometer_data = normalize_data(radiometer_data) 
    # data = data.drop_vars(['liquid', 'precip_rate', 'time_5M', 'station', 'time', 'precip_total', 'precip', 'precip_max_intensity'])
    
    meso_features = ['elev', 'tair', 'ta9m', 'tslo', 'relh', 'srad', 
            'pres', 'wspd_sonic', 'wmax_sonic', 'wssd_sonic', 'wdir_sonic',
            'wdsd_sonic', 'wspd_prop', 'wmax_prop', 'wssd_prop', 'wdir_prop',
            'wdsd_prop', 'wspd_merge', 'wmax_merge', 'wssd_merge', 'wdir_merge',
            'wdsd_merge', 'snow_depth', 'sin_time_of_day','cos_time_of_day', 'sin_day_of_year', 'cos_day_of_year']
    
    
    # Find alternatve to switching to pandas dataframe 
    mesonet_data = data[meso_features]
    # mesonet_data = mesonet_data[meso_features] 

    print(mesonet_data.head())
    
    # tf_dataset = tf.data.Dataset.zip((ground_truth, radiometer_data, radar_data))
    
    return data 

### Experiment Execution Functions ###

def execute_exp():
    
    # Load the mesonet data. xarray dataset small enough to fit in memory.
    # as xarray uses dask implementation to handle large datasets and is very quick.  
    mesonet_data = load_data() 
    
    # Preprocess the data 
    mesonet_data = preprocess_mesonet_data(mesonet_data)
    
    # Filter the data where precipitation rate is 0 
    # mesonet_data = mesonet_data.where(mesonet_data.precip_rate > 0)
    # mesonet_data = mesonet_data.fillna(0)
    
    # Build tensorflow dataset 
    tf_dataset = build_tf_dataset(mesonet_data) 
    
    print('Data loaded successfully')
    
    
    return None 

if __name__ == '__main__':
    
    # Make the parser object global so we have access to the arguments in other functions 
    global args 
    args = create_parser()
    
        #Initialize Weights and Biases 
    
    run_name = f'{args.station}_{args.start_time}_{args.end_time}_dataprocessing_test'
    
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
    

    

    
    