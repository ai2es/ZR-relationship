
# imports 
from genericpath import isfile
import os 
import xarray as xr
import numpy as np
import pandas as pd
import glob
import argparse
import wandb
import random


def create_parser():
    '''
    Create argument parser
    '''
    parser = argparse.ArgumentParser(description='Create a dataset from the mesonet data', fromfile_prefix_chars='@')
    
    
    # Add the year, month and day of the data 
    parser.add_argument('--year', type=int, default=2021, help='Year of the data')
    parser.add_argument('--month', type=int, default=1, help='Month of the data')
    parser.add_argument('--day', type=int, default=1, help='Day of the data')
    
    
    # Station Details 
    parser.add_argument('--station', type=str, help='Station name')
    
    
    # Path to read and write the data
    parser.add_argument('--mesonet_base_path', type=str, default='/home/vishnupk/ai2es/vishnupk/NYSM/NYSM/archive/nysm/netcdf/proc/', help='Base path of the mesonet data')
    parser.add_argument('--output_path', type=str, default= '/scratch/vishnupk/', help='Output path of the dataset')
    
    
    # Execution parameters
    parser.add_argument('--nogo', action='store_true', help='Do not create the dataset')
    
    return parser.parse_args()


def create_ds(args):
    
    # Print Namespace
    print(args)
    
    
    # Create Variables from the arguments (Not needed if directly using args)
    year = args.year
    month = args.month
    station_name = args.station
    mesonet_base_path = args.mesonet_base_path
    out_path = args.output_path
    
    # Create output directory if it doesn't exist
    if not os.path.exists(out_path):
        os.makedirs(out_path)
    
    if os.path.isfile(out_path + f'rainy_{station_name}_{year}{month:02d}.pkl'):
        print(f'File already exists: {out_path}rainy_{station_name}_{year}{month:02d}.pkl')
        return
        
    # Read the mesonet data
    if not args.nogo:
        print(f'Merging the mesonet data from all the days in the month: {args.month}...') 
        ds = xr.merge([xr.open_dataset(f) for f in glob.glob(f'{mesonet_base_path}/{year}/{month:02d}/*nc')])
    
        # Convert the xarray dataset to a pandas dataframe
        mesonet_id = ds.station.searchsorted(station_name)
        df = ds.isel(station=mesonet_id).to_dataframe()
        
        print(f'Station Name: {station_name}, mesonet index: {mesonet_id}')
        
        # update by creating a column for the precipitation rate 
        df['precip_rate'] = df['precip'].diff().fillna(0)
        
        # Take care of the new day when the cummulative rain is reset to 0 
        indexes = df[df['precip_rate'] < 0].index
        df.loc[indexes, 'precip_rate'] = df.loc[indexes, 'precip']


        # Rainy days
        rainy_days = df[df['precip_rate'] > 0]

        # Print the rainy days 
        print(f'Number of rainy days: {rainy_days.shape[0]}') 
        
        # Save it as pkl file 
        print(f'Saving the data to: {out_path}rainy_{station_name}_{year}{month:02d}.pkl') 
        rainy_days.to_pickle(out_path + f'rainy_{station_name}_{year}{month:02d}.pkl')
        print('...')
        print('Done!') 

        
    

if __name__ == "__main__":
    
    args = create_parser()
    
    if args is None:
        args = create_parser()
        
    wandb.init(project='ZR', 
               entity='vishnupk',
               dir='/scratch/vishnupk/', 
               config=args,
               job_type='create_dataset'
               )
    
    create_ds(args)
# end main