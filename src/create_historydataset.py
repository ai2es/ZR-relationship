import xarray as xr 
import numpy as np 
import matplotlib.pyplot as plt 
import argparse 
import os 
import datetime
import wandb
import tensorflow as tf 

def jupyter_args():
    
    args = argparse.Namespace()
    
    args.radar_path = '/home/vishnupk/ai2es/vishnupk/mesonet/radar_images/'
    args.mesonet_path = '/home/vishnupk/ai2es/vishnupk/mesonet/radar/'
    args.radiometer_path = '/home/vishnupk/ai2es/vishnupk/mesonet/radiometer/'
    
    args.start_time = '2018-01-01 00:00:00'
    args.end_time = '2018-02-01 00:00:00'
    args.station = 'BRON'
    
    args.cache_path = None
    args.cache = False
    
    
    return args

def create_parser():
    '''
    This function creates a parser object that contains the arguments for the script. 
    '''
    
    parser = argparse.ArgumentParser(description='Create a dataset for the Rainfall model', fromfile_prefix_chars='@')
    
    parser.add_argument('--radar_path', type=str, default='/home/vishnupk/ai2es/vishnupk/mesonet/radar_images/', help='Path to the radar data', required=False)  
    parser.add_argument('--mesonet_path', type=str, default='/home/vishnupk/ai2es/vishnupk/mesonet/radar/', help='Path to the mesonet data', required=False)
    parser.add_argument('--radiometer_path', type=str, default='/home/vishnupk/ai2es/vishnupk/mesonet/radiometer/', help='Path to the radiometer data', required=False)
    
    # Temporary for multiple file generation 
    parser.add_argument('--year', type=str, default='2018', help='Start time for the dataset', required=True)
    parser.add_argument('--month', type=str, default='01', help='Start time for the dataset', required=False)
    
    parser.add_argument('--start_time', type=str, default='2018-01-01 00:00:00', help='Start time for the dataset', required=False)
    parser.add_argument('--end_time', type=str, default='2018-02-01 00:00:00', help='End time for the dataset', required=False)
    parser.add_argument('--station', type=str, default='BRON', help='Station name for the dataset', required=False)
    
    parser.add_argument('--cache_path', type=str, default=None, help='Path to the cache file', required=False)
    parser.add_argument('--cache', type=bool, default=False, help='Cache the data', required=False)
    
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
    
    # For cases where the data is in the same year 
    
    if start_time.year == end_time.year:
        datasets.append(f'{args.mesonet_path}{start_time.year}/radar_{args.station}.nc')
    else:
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
    
    if start_time.year == end_time.year: 
        datasets.append(f'{args.radiometer_path}{start_time.year}/PROF_{args.station}.nc')
    
    else:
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

def get_all_radiometer_data(all_data, time):
    '''
    @param: all_data: xarray dataset that contains all the radiometer data
    @param: time: time slice for which we need the data
    @return: data: all radiometer data with the time slice
    
    This function gets the liquid data from the radiometer data that is nearest to the time slice and returns the liquid data.
     
    '''
    
    # get the liquid data from the radiometer data that is nearest to the time slice 
    data = all_data.sel(time = time, method='nearest')
    
    # Dropping these variables allows us to merge the data with mesonet data 
    data = data.drop_vars('time')
    data = data.drop_vars('station')
    
    return data

def get_radar_data_from_filename(filenames):
    
    # For the case where adding radiometer data to the 
    # mesonet data increases the dimensionality of the data. 
    
    radar_data = [] 
    
    for filename in filenames:
        
        # print(filename.shape)

        filename = str(filename)
        filename = filename.split('/')[-1]
        if filename.endswith(']'):
            filename = filename.split("'")[0]
            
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
    
    # sin_time_day = xr.DataArray()
    
    # Add Time Encoding to the mesonet data 
    mesonet_data = mesonet_data.assign(sin_time_of_day = xr.DataArray(np.sin(2*np.pi*mesonet_data.time_5M.dt.hour/24)))
    mesonet_data = mesonet_data.assign(cos_time_of_day = xr.DataArray(np.cos(2*np.pi*mesonet_data.time_5M.dt.hour/24))) 
    mesonet_data = mesonet_data.assign(sin_day_of_year = xr.DataArray(np.sin(2*np.pi*mesonet_data.time_5M.dt.dayofyear/365))) 
    mesonet_data = mesonet_data.assign(cos_day_of_year = xr.DataArray(np.cos(2*np.pi*mesonet_data.time_5M.dt.dayofyear/365)))
    
    # Load the radiometer data, this data is independent but we will merge the data with mesonet data to have even time slices. 
    radiometer_data = load_radiometer_data()
    
    # Merge Mesonet and Radiometer Liquid data 
    # This also adds a notion of range to the mesonet data. 
    liquid_data = get_radiometer_liquid(radiometer_data, mesonet_data.time_5M) 
    
    all_radiometer_data = get_all_radiometer_data(radiometer_data, mesonet_data.time_5M) 
    
    # Add the liquid data to the mesonet data 
    mesonet_data = mesonet_data.assign(liquid = liquid_data)  
    
    return mesonet_data, all_radiometer_data 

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

def shift_data(data, time_shift):
    '''
    @param: data: xarray dataset
    @param: time_shift: time shift for the data
    @return: shifted data
    
    This function shifts the data by the time shift. 
    
    '''
    
    shifted_data = data.shift(time_5M=time_shift) 
    
    return shifted_data 

def new_preprocess_mesonet_steps(data):
    
    # 1. Calculate the precipitation rate 
    temp_data = data.precip.diff('time_5M', label='lower') 
    temp_data = temp_data.fillna(0) 
    temp_data = temp_data.where(temp_data > 0, 0) 
    data = data.assign(precip_rate = temp_data) 
    
    # combine the data with the previous time slices 
    mesonet_data_t1 = shift_data(data, 1)
    mesonet_data_t2 = shift_data(data, 2) 
    mesonet_data_t3 = shift_data(data, 3) 
    mesonet_data_t4 = shift_data(data, 4) 
    
    data = xr.concat([data, mesonet_data_t1, mesonet_data_t2, mesonet_data_t3, mesonet_data_t4], dim='Tminus') 
    
    return data, temp_data 

def radiometer_shift_data(data):
    
    radiometer_data_t1 = data.shift(time_5M=1)
    radiometer_data_t2 = data.shift(time_5M=2)
    radiometer_data_t3 = data.shift(time_5M=3)
    radiometer_data_t4 = data.shift(time_5M=4) 
    
    data = xr.concat([data, radiometer_data_t1, radiometer_data_t2, radiometer_data_t3, radiometer_data_t4], dim='Tminus') 
    
    return data 

def main_execute():
    
    # Load the data 
    mesonet_data, r = load_data() 
    del r 
    radiometer_data = load_radiometer_data() 
    
    # Add radiometer data to the mesonet data 
    radiometer_data = get_all_radiometer_data(radiometer_data, mesonet_data.time_5M)
    
    # get reflectivity data from the filenames 
    radar_files = mesonet_data.reflectivity.values 
    # Add shift to the data 
    mesonet_data, gt = new_preprocess_mesonet_steps(mesonet_data) 
    
    radiometer_data = radiometer_shift_data(radiometer_data) 
    
    # Transpose data 
    mesonet_data = mesonet_data.transpose('time_5M', 'Tminus', 'range')
    radiometer_data = radiometer_data.transpose('time_5M', 'Tminus', 'range')     
    
    # print(mesonet_data)
    # print(radiometer_data)
    
    gt = mesonet_data.sel(Tminus=0).precip_rate.values
    
    # mesonet_data = np.nan_to_num(mesonet_data.values) 
    # print('Converting NaNs to 0s')
    # print(radiometer_data)
    # print(mesonet_data) 
    
    # carryover only the variables that are needed from the mesonet data 
    meso_features = ['elev', 'tair', 'ta9m', 'tslo', 'relh', 'srad', 
            'pres', 'wspd_sonic', 'wmax_sonic', 'wssd_sonic', 'wdir_sonic',
            'wdsd_sonic', 'wspd_prop', 'wmax_prop', 'wssd_prop', 'wdir_prop',
            'wdsd_prop', 'wspd_merge', 'wmax_merge', 'wssd_merge', 'wdir_merge',
            'wdsd_merge', 'snow_depth', 'sin_time_of_day','cos_time_of_day', 'sin_day_of_year', 'cos_day_of_year']
    
    mesonet_data = mesonet_data[meso_features] 
    

    # Convert the data to xarray dataarray 
    
    mesonet_data = mesonet_data.to_dataarray() 
    radiometer_data = radiometer_data.to_dataarray() 
    
    # retranspose the data arrays becuase variables are showing up as primaray dimensions 
    mesonet_data = mesonet_data.transpose('time_5M', 'Tminus', 'variable')
    radiometer_data = radiometer_data.transpose('time_5M', 'Tminus', 'range', 'variable')  

    
    # Normalize the data 
    mesonet_data = normalize_data(mesonet_data) 
    radiometer_data = normalize_data(radiometer_data) 
    
    # Convert the NaNs to 0s 
    mesonet_data = np.nan_to_num(mesonet_data)
    radiometer_data = np.nan_to_num(radiometer_data)
    
    # print the shapes of the data
    
    print(mesonet_data.shape) 
    print(radiometer_data.shape) 
    
    # get that radar data 
    # print(radar_files)
    radar_data = get_radar_data_from_filename(radar_files) 
    radar_data = normalize_data(radar_data) 
    
    radar_data = xr.DataArray(radar_data, dims=['time_5M', 'dim_y', 'dim_x', 'elevations']) 
    radar_data = radar_data.to_dataset(name='reflectivity')
    radar_data = radiometer_shift_data(radar_data) 
    radar_data = radar_data.to_dataarray() 
    radar_data = radar_data.transpose('time_5M', 'Tminus', 'dim_y', 'dim_x', 'elevations', 'variable') 
    radar_data = np.nan_to_num(radar_data)  
    print(radar_data.shape)
    
    
    mesonet_data = tf.convert_to_tensor(mesonet_data)
    radiometer_data = tf.convert_to_tensor(radiometer_data) 
    radar_data = radar_data.values
    radar_data = np.squeeze(radar_data, axis=5)  
    radar_data = tf.convert_to_tensor(radar_data) 
    gt = tf.convert_to_tensor(gt) 
    
    
    tf_dataset = tf.data.Dataset.from_tensor_slices(((mesonet_data, radiometer_data, radar_data), gt)) 
    
    month = datetime.datetime.strptime(args.start_time, '%Y-%m-%d %H:%M:%S').month 
    year = datetime.datetime.strptime(args.start_time, '%Y-%m-%d %H:%M:%S').year
    tf_dataset.save(f'/scratch/vishnupk/datasets/BRON_{year}_dataset')
        
    return None


if __name__ == '__main__': 
    
    global args
    
    #args = jupyter_args()
    args = create_parser() 
    
    # month = args.month
    # month = int(month)
    # if month == 12:
    #     year = str(int(args.year) + 1)
    #     month = '01'
    # else:
    #     year = args.year 
    #     month = month + 1
    #     month = str(month) 
    year = str(int(args.year) + 1)
    
    args.start_time = f'{args.year}-01-01 00:00:00'
    args.end_time = f'{year}-01-01 00:00:00' 
    
    run = wandb.init(project='ZR', 
            entity='ai2es',
            name='history_dataset', 
            dir='/scratch/vishnupk/wandb', 
            config=args,
            job_type='Test',
            tags=['history_dataset','Tensorflow']
            )
    
    main_execute() 
    
    run.finish()