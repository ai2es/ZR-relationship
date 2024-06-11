# All of the code in one file.
# Built as a test file to see if the code works. 

import numpy as np
import pandas as pd 
import os 
import sys 
import nexradaws
# os.environ["KERAS_BACKEND"] = "tensorflow"
# import keras 
# from keras import layers 
# import tensorflow as tf


import glob
import netCDF4 as nc

# Read the files in from the mesonet station to get a particular station's data 

station_id = "VOOR"
year = 2021 
month = 5 
day = 20 

mesonet_base_path = '/home/vishnupk/ai2es/vishnupk/NYSM/NYSM/archive/nysm/netcdf/proc/'
ds = xr.open_dataset(f'{mesonet_base_path}/{year}/{month}/*{day}.nc')


# netcdf file 

