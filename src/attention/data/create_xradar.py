import xarray as xr 
import numpy as np 
import os 
import glob 

path = '/ourdisk/hpc/ai2es/datasets/MRMS/2021/20210101/MergedReflectivityQCComposite_00.50/compressed/'

globbedFiles = sorted(glob.glob(os.path.join(path+'/*.grib2')))

print(globbedFiles)

data = xr.open_mfdataset(globbedFiles, combine='by_coords', parallel=True, chunks={'time': 1})

print('Read in data') 
min_lat = 40.47658 
max_lat = 45.01586 

min_lon = -79.76259 + 360
max_lon = -71.77749 + 360

data = data.sel(
    longitude=slice(min_lon, max_lon),
    latitude=slice(45.01586, 40.47658), 
)

print('Sliced data for NY state')

data.to_netcdf('NY_MRMS_2021.nc', mode='w', format='NETCDF4', unlimited_dims='time') 

# use that to slice the station data from input data 