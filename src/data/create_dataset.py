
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
import datetime
import re
import pytz
import nexradaws
import pyart 
import warnings 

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

def get_radar_name(mesonet_station):
    radar_meso_map = pd.read_csv('/home/vishnupk/ai2es/ZR-relationship/src/data/radar_meso_map.csv')
    radar = radar_meso_map[radar_meso_map['mesonet'] == mesonet_station].radar
    return radar.astype(str).values[0] 

def create_rainy_ds(args):
    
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
        print('Reading file instead...')
        rainy_days = pd.read_pickle(f'{out_path}rainy_{station_name}_{year}{month:02d}.pkl')
        return rainy_days
        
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
        
        return rainy_days

        
def add_radar_data(rainy_days, args):
    
    indexes = rainy_days.index
    site_lat = rainy_days['lat'].iloc[1]
    site_lon = rainy_days['lon'].iloc[1]
    radar_id = get_radar_name(args.station) # Closest Radar to the station
    print(radar_id.upper())
    awsConn = nexradaws.NexradAwsInterface() 
    eastern_timezone = pytz.timezone('UTC')
    reflectivity = []
    download_scans =[]

    print('len of indexes: ', len(indexes))
    
    for index in indexes:
        dt1 = datetime.datetime.strptime(str(index), '%Y-%m-%d %H:%M:%S')
        delta = datetime.timedelta(minutes=10)
        start = eastern_timezone.localize(dt1 - delta)
        end = eastern_timezone.localize(dt1)
        radar_scans = awsConn.get_avail_scans_in_range(start, end, radar_id)
        # print(radar_scans)

        if radar_scans[-1].filename[-3:] != 'MDM':
            radar_scans = radar_scans[-1]

        else :
            radar_scans = radar_scans[-2]
            
        download_scans.append(radar_scans)
    
    print('Number of Files to download: ', len(download_scans))
    
    print('Downloading the radar data...') 
    print('...')
    reflectivity = []
    results = awsConn.download(download_scans, '/home/vishnupk/ai2es/vishnupk/radar-cache/', keep_aws_folders=True)
    for count, scan in enumerate(results.iter_success()):
        radar = scan.open_pyart()
        radar_ds = pyart.util.columnsect.get_field_location(radar, site_lat, site_lon)
        rf = radar_ds['reflectivity'].data
        
        wandb.log({'reflectivity': np.max(rf.tolist())}) 
        
        reflectivity.append(rf.tolist())
        
        #remove previously printed line 
        print(f'Reflectivity from File {count} read!')
    
    ################### FOR TEST ONLY ##############################    
    # test = True
    # rainy_days = rainy_days.iloc[1:4] 
    ################################################################
    
    rainy_days.loc[:,'reflectivity'] = reflectivity
    
    # wandb.log('reflectivity', rainy_days['reflectivity'])
    
    # Save it as pkl file 
    print(f'Saving the data to: {args.output_path}rr_{args.station}_{args.year}{args.month:02d}.pkl')
    # if not test:
    rainy_days.to_pickle(args.output_path + f'rr_{args.station}_{args.year}{args.month:02d}.pkl')
    print('...')
    print('Done!') 
    return rainy_days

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
    
    ds = create_rainy_ds(args)

    if ds is not None:
        wandb.log({'Number of rainy days': ds.shape[0]})
        
        with warnings.catch_warnings(action = 'ignore'):
            add_radar_data(ds, args)
    
    wandb.finish() 
    print('Done!') 
# end main