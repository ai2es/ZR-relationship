from datetime import date
from os import close
from arrow import get
import xarray as xr 
import pandas as pd 
import numpy as np 
import wandb
import argparse 
import glob 
import pyart 
import fsspec
import warnings 
warnings.filterwarnings("ignore")

def create_parser():
    
    parser = argparse.ArgumentParser(description='Add radar data to the mesonet data.')
    
    parser.add_argument('--year', type=str, default = '2015', help='Year to run the model for.')
    parser.add_argument('--base_dir', type=str, default = '/home/vishnupk/ai2es/vishnupk/mesonet/stations', help='Base directory for the mesonet data.')
    parser.add_argument('--outputpath', type=str, default = '/home/vishnupk/ai2es/vishnupk/mesonet/radar', help='Output path for the mesonet data.')
    parser.add_argument('--default_radar', type=str, default = 'noaa-nexrad-level2/2017/01/19/KTYX/KTYX20170119_131418_V06', help='Default radar data file to use.')
    
    return parser.parse_args()

def get_closest_file(files, time):
    
    from datetime import datetime
    import numpy as np
    
    times = [datetime.strptime(file.split('/')[-1].split('_')[1], '%H%M%S') for file in files]
    times = np.array(times)
    # Compare only hour, minute and second 
    times = np.array([datetime(time.year, time.month, time.day, t.hour, t.minute, t.second) for t in times])
    naive = time.replace(tzinfo=None)
    closest_time = np.argmin(np.abs(times - naive))
    file = files[closest_time]
    
    return file 

def get_reflectivity_file(time, radar, lat, lon, fs):
    
    import numpy  as np
    import datetime
    #
    time = datetime.datetime.strptime(str(time), '%Y-%m-%d %H:%M:%S')
    time = datetime.datetime(time.year, time.month, time.day, time.hour, time.minute).replace(tzinfo=datetime.timezone.utc)
    
    # Get the radar data
    
    
    # Check if we can get minute precision data first 
    files = sorted(fs.glob(f"s3://noaa-nexrad-level2/{time.year}/{time.month:02}/{time.day:02}/{radar}/{radar}{time.strftime('%Y%m%d_%H%M')}*"))
    
    if files == []:
        # Check for the entire hour
        files = sorted(fs.glob(f"s3://noaa-nexrad-level2/{time.year}/{time.month:02}/{time.day:02}/{radar}/{radar}{time.strftime('%Y%m%d_%H')}*"))
    
    
    # Extract the reflectivity data
    
    # Choose the file that is closest to the time 
    try:
        closest_file = get_closest_file(files, time)
        args.default_radar = closest_file
        # print(closest_file)
    
    except:
        closest_file = args.default_radar
        # print('Using default radar file:', closest_file)
        
    return closest_file
    
    # radar = pyart.io.read_nexrad_archive(f's3://{closest_file}')
    # radar_ds = pyart.util.columnsect.get_field_location(radar, lat, lon)
    # rf = radar_ds['reflectivity'].data
    
    # # Make the length of the reflectivity data 24 if it is less than that 
    # if len(rf) < 24:
    #     rf = np.pad(rf, (0, 24-len(rf)), 'constant', constant_values=(0, 0))
    
    # return rf
    
def get_radar_data(df, radar, lat, lon):
    '''
    This function will get the radar data for the mesonet data. 
    '''
    df['time'] = pd.to_datetime(df.index)
    fs = fsspec.filesystem("s3", anon=True)
    df['reflectivity'] = df['time'].apply(lambda x: get_reflectivity_file(x, radar, lat, lon, fs))
    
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
    # print(new_df)
    
    new_df.to_xarray().to_netcdf(f'{args.outputpath}/{args.year}/radar_{station}.nc')
    
    return None

if __name__ == '__main__':
    
    args = create_parser()
    # print(args)
    print('Initializing wandb...')
    
    run = wandb.init(project='radar_data', 
            entity='vishnupk',
            name=f'Radar_{args.year}', 
            dir='/scratch/vishnupk/wandb', 
            job_type='Data Generation',
            )
    
    files = glob.glob(f'{args.base_dir}/{args.year}/*.nc')
    
    
    for file in files:
        print(file)
        execute(file, args)
        print('Done for file:', file)
        print('-----------------------------------')
        print('-----------------------------------')
    
    run.finish()
        