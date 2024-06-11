# imports 
import sys 
import os 
import xarray as xr
import numpy as np
import pandas as pd
import glob
import argparse

def create_parser():
    '''
    Create argument parser
    '''
    # Create an argument parser
    parser = argparse.ArgumentParser(description='Parser for creating pkl file from the netcdf data', fromfile_prefix_chars='@')

    # Add arguments for year, month, day, and location of the data. 
    parser.add_argument('--year', type=int, default = 2021, help='Year of the data')
    parser.add_argument('--month', type=int, default = 5, help='Month of the data')
    # parser.add_argument('--day', type=int, default = 20,help='Day of the data')
    # parser.add_argument('--hour', type=str, default = "*", help='Hour of the data in string format') # Hour is defined as a string because we can have multiple hours.
    # parser.add_argument('--minute', type=int, default = 0, help='Minute of the data')
    # parser.add_argument('--second', type=int, default = 0, help='Second of the data')
    # parser.add_argument('--location', type=str, default = None, help='Location of the radar data') # if None will take the closest radar location to the mesonet location
    parser.add_argument('--mesonet_location', type=str, default = "VOOR", help='Location of the data')
    # parser.add_argument('--storePath', type=str, default = '/ourdisk/hpc/ai2es/vishnupk/radar/NEXRAD', help='Path to store the radar data')
    return parser

def execute_exp(args):
    if args is None:
        args = create_parser().parse_args() 
    
    # Read the mesonet data 
  
    year = args.year
    month = args.month
    station_name = args.mesonet_location
    mesonet_base_path = '/home/vishnupk/ai2es/vishnupk/NYSM/NYSM/archive/nysm/netcdf/proc/'

    ds = xr.merge([xr.open_dataset(f) for f in glob.glob(f'{mesonet_base_path}/{year}/{month:02d}/*nc')])

    # Convert the xarray dataset to a pandas dataframe
    mesonet_id = ds.station.searchsorted(station_name)
    df = ds.isel(station=mesonet_id).to_dataframe()

    # update by creating a column for the precipitation rate 
    df['precip_rate'] = df['precip'].diff().fillna(0)

    # Take care of the new day when the cummulative rain is reset to 0 
    indexes = df[df['precip_rate'] < 0].index
    df.loc[indexes, 'precip_rate'] = df.loc[indexes, 'precip']

    # Save it as pkl file 
    df.to_pickle(f'/home/vishnupk/ai2es/vishnupk/mesonet/{station_name}_{year}{month:02d}.pkl')
    print(f"Saved the mesonet data for {station_name} for {year}-{month}")



if __name__ == "__main__":
    args = create_parser().parse_args()
    execute_exp(args)

    # print(args)


