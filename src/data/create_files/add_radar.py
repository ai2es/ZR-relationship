from html import parser
from pdb import run
import xarray as xr 
import pandas as pd 
import numpy as np 
import os 
import wandb
import argparse 
from multiprocessing import Process
import glob 

def create_parser():
    
    parser = argparse.ArgumentParser(description='Add radar data to the mesonet data.')
    
    parser.add_argument('--year', type=str, default = '2016', help='Year to run the model for.')
    parser.add_argument('--base_dir', type=str, default = '/home/vishnupk/ai2es/vishnupk/mesonet/stations', help='Base directory for the mesonet data.')
    
    
    return parser.parse_args()

def get_radar_data(df):
    '''
    This function will get the radar data for the mesonet data. 
    '''
    return None
    

if __name__ == '__main__':
    args = create_parser()
    # print(args)
    
    run = wandb.init(project='Create_datasets', 
            entity='vishnupk',
            name=f'Add Radar Data_{args.year}', 
            dir='/scratch/vishnupk/wandb', 
            job_type='Data Generation',
            )
    
    files = glob.glob(f'{args.base_dir}/{args.year}/*.nc')
                
    for file in files:
        print(file)
        mesonet = xr.open_dataset(file)
        df = mesonet.to_dataframe()
        lat = df['lat'].values[0]
        lon = df['lon'].values[0] 
        print(lat, lon) 
        break
        