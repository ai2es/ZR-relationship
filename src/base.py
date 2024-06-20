# Description: Base file for importing libraries and setting up the environment

import os 
import argparse
import pyart
import fsspec
from metpy.plots import USCOUNTIES
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import warnings
warnings.filterwarnings("ignore")

import glob
import netCDF4 as nc
import numpy as np
import pandas as pd
import xarray as xr
import datetime # To convert Unix time to current time datetime.fromtimestamp(#UNIX_TIME) 
import pytz  
import time 
import s3fs
from src.data.legacy import download 
from src.data.legacy.parser import create_parser


# def create_parser():
#     '''
#     Create argument parser
#     '''
#     # Create an argument parser
#     parser = argparse.ArgumentParser(description='Data Downloader', fromfile_prefix_chars='@')

#     # Add arguments for year, month, day, and location of the data. 
#     parser.add_argument('--year', type=int, default = 2021, help='Year of the data')
#     parser.add_argument('--month', type=int, default = 5, help='Month of the data')
#     parser.add_argument('--day', type=int, default = 20,help='Day of the data')
#     parser.add_argument('--hour', type=str, default = "*", help='Hour of the data in string format') # Hour is defined as a string because we can have multiple hours.
#     # parser.add_argument('--minute', type=int, default = 0, help='Minute of the data')
#     # parser.add_argument('--second', type=int, default = 0, help='Second of the data')
#     parser.add_argument('--location', type=str, default = "KENX", help='Location of the data')
#     parser.add_argument('--mesonet_location', type=str, default = "VOOR", help='Location of the data')

#     return parser


def execute_exp(args):
    """
    Execute the experiment with the given arguments 
    """    
    
    if args is None:
        # parse the command line arguments
        args = create_parser().parse_args()
    # Print the arguments
    print(args)
    
    
    # get all the files for the given date and location 
    radar_files = download.return_filenames(args) 
    precip_files = download.get_precip_files(args)
    
    print("radar files")
    print(radar_files)

    print("Precip files")
    print(precip_files)
    
    # Extract the reflectivity data from the radar files 
    radar = download.getRadarData(radar_files[0])
    # radar = pyart.io.read_nexrad_archive(f's3://{radar_files[0]}')
    reflectivity = radar.fields['reflectivity']['data']
    # Extract the precipitation data from the precip files
    precip = nc.Dataset(precip_files[0])
    return None


if __name__ == "__main__":
    args = create_parser().parse_args()
    execute_exp(args)