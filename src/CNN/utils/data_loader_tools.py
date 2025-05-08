import os 
import numpy as np 
import pandas as pd 
import xarray as xr 
import datetime 
import argparse 

def load_data(args):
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
    mesonet_data = load_mesonet_data(args)
    
    sin_time_day = xr.DataArray()
    
    # Add Time Encoding to the mesonet data 
    mesonet_data = mesonet_data.assign(sin_time_of_day = xr.DataArray(np.sin(2*np.pi*mesonet_data.time_5M.dt.hour/24)))
    mesonet_data = mesonet_data.assign(cos_time_of_day = xr.DataArray(np.cos(2*np.pi*mesonet_data.time_5M.dt.hour/24))) 
    mesonet_data = mesonet_data.assign(sin_day_of_year = xr.DataArray(np.sin(2*np.pi*mesonet_data.time_5M.dt.dayofyear/365))) 
    mesonet_data = mesonet_data.assign(cos_day_of_year = xr.DataArray(np.cos(2*np.pi*mesonet_data.time_5M.dt.dayofyear/365)))
    
    # Load the radiometer data, this data is independent but we will merge the data with mesonet data to have even time slices. 
    radiometer_data = load_radiometer_data(args)
    
    # Merge Mesonet and Radiometer data 
    liquid_data = get_radiometer_liquid(radiometer_data, mesonet_data.time_5M) 
    
    all_radiometer_data = get_all_radiometer_data(radiometer_data, mesonet_data.time_5M) 
    
    # Add the liquid data to the mesonet data 
    mesonet_data = mesonet_data.assign(liquid = liquid_data)  
    
    return mesonet_data
    
def load_mesonet_data(args):
    '''
    @param: args: parser object that contains the paths to the data sources 
    @return: mesonet_data 
    
    This function loads the mesonet data from the path provided in the parser object.  
    it handles data loading for multiple years and multiple files.  
    '''
    start_time = datetime.datetime.strptime(args.start_time, '%Y-%m-%d %H:%M:%S') 
    end_time = datetime.datetime.strptime(args.end_time, '%Y-%m-%d %H:%M:%S') 

    datasets = [] 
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

def load_radiometer_data(args): 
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