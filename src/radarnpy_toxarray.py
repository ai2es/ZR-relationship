import os
import numpy as np
import xarray as xr
import dask.array as da
import datetime  

# Directory containing your .npy files
npy_dir = '/home/vishnupk/ai2es/vishnupk/mesonet/radar_images/BRON/2020/'

# List all .npy files in the directory
npy_files = [os.path.join(r, file) for r, d, f in os.walk(npy_dir, topdown=True) for file in f if file.endswith('.npy')]

# Define a function to lazily load .npy files into Dask arrays
def load_npy_to_dask(file):
    # Load the numpy file with Dask
    data = da.from_array(np.load(file), chunks=(1000, 1000, 1000))  # Adjust chunk size based on available memory
    return data

def get_date_time_from_filename(filename):
    filename = str(filename)
    filename = filename.split('/')[-1]
    if filename.endswith(']'):
        filename = filename.split("'")[0]
    date = filename.split('_')[0][4:]
    time = filename.split('_')[1] 
    return date + time



# Example: Load the .npy files into a list of Dask arrays
dask_arrays = [load_npy_to_dask(file) for file in npy_files]

# Combine all the Dask arrays into a single xarray DataArray
xarray_data = xr.concat([xr.DataArray(dask_array) for dask_array in dask_arrays], dim='time')

time_array = []
for file in npy_files:
    time_array.append(datetime.datetime.strptime(get_date_time_from_filename(file), '%Y%m%d%H%M%S'))

# Example of working with xarray
print(xarray_data)

xarray_data = xarray_data.assign_coords(time = time_array)

xarray_data.to_netcdf('/home/vishnupk/ai2es/vishnupk/mesonet/radar_images/BRON/2020/BRON_2020.nc') # Save to NetCDF file 