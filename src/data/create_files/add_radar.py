import xarray as xr 
import pandas as pd 
import numpy as np 
import os 
import wandb
import argparse 
from multiprocessing import Process, process
import glob 
import datetime 
import pytz
import pyart 
import fsspec

def create_parser():
    
    parser = argparse.ArgumentParser(description='Add radar data to the mesonet data.')
    
    parser.add_argument('--year', type=str, default = '2015', help='Year to run the model for.')
    parser.add_argument('--base_dir', type=str, default = '/home/vishnupk/ai2es/vishnupk/mesonet/stations', help='Base directory for the mesonet data.')
    parser.add_argument('--outputpath', type=str, default = '/home/vishnupk/ai2es/vishnupk/mesonet/radar', help='Output path for the mesonet data.')
    
    return parser.parse_args()

def get_reflectivity(time, radar, lat, lon):
    
    import numpy  as np 
    # Get the radar data
    fs = fsspec.filesystem("s3", anon=True)
    
    # Check if we can get minute precision data first 
    files = sorted(fs.glob(f"s3://noaa-nexrad-level2/{time.year}/{time.month:02}/{time.day:02}/{radar}/{radar}{time.strftime('%Y%m%d_%H%M')}*_V06"))
    
    # if not get hourly data 
    if files == []:
        files = sorted(fs.glob(f"s3://noaa-nexrad-level2/{time.year}/{time.month:02}/{time.day:02}/{radar}/{radar}{time.strftime('%Y%m%d_%H')}*_V06"))

    print(files)
    
    # Extract the reflectivity data
    radar = pyart.io.read_nexrad_archive(f's3://{files[0]}')
    radar_ds = pyart.util.columnsect.get_field_location(radar, lat, lon)
    rf = radar_ds['reflectivity'].data
    
    # Make the length of the reflectivity data 24 if it is less than that 
    if len(rf) < 24:
        rf = np.pad(rf, (0, 24-len(rf)), 'constant', constant_values=(0, 0))
    
    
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
        execute(file, args)
        print('Done for file:', file)
        
        