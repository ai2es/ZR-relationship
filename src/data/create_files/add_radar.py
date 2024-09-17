from html import parser
from pdb import run
from arrow import get
import xarray as xr 
import pandas as pd 
import numpy as np 
import os 
import wandb
import argparse 
from multiprocessing import Process, process
import glob 
import datetime 
import nexradaws 
import pytz
import pyart 

def create_parser():
    
    parser = argparse.ArgumentParser(description='Add radar data to the mesonet data.')
    
    parser.add_argument('--year', type=str, default = '2015', help='Year to run the model for.')
    parser.add_argument('--base_dir', type=str, default = '/home/vishnupk/ai2es/vishnupk/mesonet/stations', help='Base directory for the mesonet data.')
    parser.add_argument('--outputpath', type=str, default = '/home/vishnupk/ai2es/vishnupk/mesonet/radar', help='Output path for the mesonet data.')
    
    return parser.parse_args()

def get_reflectivity(time, radar, lat, lon):
    '''
    This function will get the reflectivity data for the mesonet data. 
    '''
    dt1 = datetime.datetime.strptime(str(time), '%Y-%m-%d %H:%M:%S')
    delta = datetime.timedelta(minutes=30)
    eastern_timezone = pytz.timezone('UTC')
    start = eastern_timezone.localize(dt1 - delta)
    end = eastern_timezone.localize(dt1)
    awsConn = nexradaws.NexradAwsInterface() 
    radar_scans = awsConn.get_avail_scans_in_range(start, end, radar)

    if radar_scans[-1].filename[-3:] != 'MDM':
        radar_scans = radar_scans[-1]

    else :
        radar_scans = radar_scans[-2]
        
    print(radar_scans)
    
    print('Downloading the radar data...') 
    print('...')
    reflectivity = []
    results = awsConn.download(radar_scans, '/home/vishnupk/ai2es/vishnupk/radar-cache/', keep_aws_folders=True)
    for count, scan in enumerate(results.iter_success()):
        radar = scan.open_pyart()
        radar_ds = pyart.util.columnsect.get_field_location(radar, lat, lon)
        rf = radar_ds['reflectivity'].data
        
       
    print(rf)
    
    return rf

def get_radar_data(df, radar, lat, lon):
    '''
    This function will get the radar data for the mesonet data. 
    '''
    
    df['time'] = pd.to_datetime(df.index)
    df['reflectivity'] = df.apply(lambda x: get_reflectivity(x['time'], radar, lat, lon), axis=1)
    
    return df
    
def get_radar_name(mesonet_station):
    radar_meso_map = pd.read_csv('/home/vishnupk/ai2es/ZR-relationship/src/data/radar_meso_map.csv')
    radar = radar_meso_map[radar_meso_map['mesonet'] == mesonet_station].radar
    return radar.astype(str).values[0] 

def execute(file, args):
    '''
    This function will execute the code. 
    '''
    mesonet = xr.open_dataset(file)
    df = mesonet.to_dataframe()
    lat = np.nanmax(df['lat'].values)
    lon = np.nanmax(df['lon'].values)
    station = df['station'].values[0]
    radar = get_radar_name(station)
    print(radar, station, lat, lon) 
    new_df = get_radar_data(df, radar, lat, lon)
    print(new_df)
    new_df.to_xarray().to_netcdf(f'{args.outputpath}/{args.year}/radar_{station}.nc')
    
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
    
    process_list = []
    
    for file in files:
        print(file)
        p = Process(target=execute, args=(file, args))
        p.start()
        process_list.append(p)
        
    for p in process_list:
        p.join()
        
        
        