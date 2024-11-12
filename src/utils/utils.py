import xarray as xr 
import numpy as np 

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

