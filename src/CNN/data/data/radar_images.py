import pandas as pd 
import glob 
import xarray as xr 
import numpy as np 
import pyart 
import warnings 
import datetime
import os     
import argparse
import wandb 
warnings.filterwarnings("ignore") 

def get_nexrad_name(file):
    
    time_hms = file.split('/')[-1].split('_')[1] 
    date_ymd =file.split('/')[-1].split('_')[0][4:] 
    ind = datetime.datetime.strptime(date_ymd+time_hms, '%Y%m%d%H%M%S').replace(tzinfo=datetime.timezone.utc) 
    
    nexrad_name = file.split('-')[-1][6:]
    nexrad_name = 'noaa-nexrad-level2/' + nexrad_name
    
    return nexrad_name, ind 
    
def check_file_exists(file, station):
    
    base = '/home/vishnupk/ai2es/vishnupk/mesonet/radar_images' 
    print(file)
    file = file.split('/')[-1]  
    # def_path = f'{base}/{station}/{file}.npy' 
    def_path = f'{args.outputpath}/{station}/{args.year}/{args.month}/{args.day}/{file}.npy'
    return os.path.exists(def_path) 

def get_radar_name(mesonet_station):
    radar_meso_map = pd.read_csv(args.radar_meso_map)
    # print(radar_meso_map.head())
    name_df = radar_meso_map[radar_meso_map['mesonet'] == mesonet_station]
    radar = name_df['radar'].values
    return radar[0]

def create_parser():
    
    parser = argparse.ArgumentParser(description='Add radar data to the mesonet data.', fromfile_prefix_chars='@')
    
    # Time data 
    parser.add_argument('--year', type=str, default = '2020', help='Year to run the data extraction for.')
    parser.add_argument('--month', type=str, default = '01', help='Month to run the data extraction for.')
    parser.add_argument('--day', type=str, default = '01', help='Day to run the data extraction for.')
    parser.add_argument('--station', type=str, default = 'BRON', help='Station to run the data extraction for.')
    
    parser.add_argument('--exp', type=int, default = 372, help='Calculate month and day with it.')
    # Directories 
    parser.add_argument('--base_dir', type=str, default = '/home/vishnupk/ai2es/vishnupk/radar-cache', help='Base directory for the radar cache files.')
    parser.add_argument('--outputpath', type=str, default = '/home/vishnupk/ai2es/vishnupk/mesonet/radar_images', help='Output path for the radar images data.')
    parser.add_argument('--mes_file_path', type=str, default = '/home/vishnupk/ai2es/vishnupk/mesonet/radar', help='Mesonet file to get the lat and lon.')
    parser.add_argument('--radar_meso_map', type=str, default = '/home/vishnupk/ai2es/ZR-relationship/src/data/radar_meso_map.csv', help='File with the radar mesonet mapping.')
    
    return parser.parse_args()

def jupyter_parser():
    
    args = argparse.Namespace()
    
    return args

def jupyter_args():
    
    args.year = '2021'
    args.month = '01'
    args.day = '01'
    args.base_dir = '/home/vishnupk/ai2es/vishnupk/radar-cache'
    args.outputpath = '/home/vishnupk/ai2es/vishnupk/mesonet/radar_images'
    args.mes_file = '/home/vishnupk/ai2es/vishnupk/mesonet/radar/2021/radar_BRON.nc'
    args.radar_meso_map = '/home/vishnupk/ai2es/ZR-relationship/src/data/radar_meso_map.csv'
    
    return args

def check_and_make_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

if __name__ == '__main__':
    
    global args 
    args = create_parser()
    
    # Create month and day from the exp number 
    if args.exp:
        args.month = str(args.exp//30 + 1) # We dont need 00 month
        args.day = str(args.exp%30)
    
    # CHECK ARGS (Day and month should be 2 digits)
    
    if len(args.day) == 1: 
        args.day = '0' + args.day 
    if len(args.month) == 1: 
        args.month = '0' + args.month
 
    # Station should be in uppercase 
    args.station = args.station.upper() 
    
    print(args)
    
    combined = args.station
    run_name = f'{combined}_{args.year}-{args.month}-{args.day}' 
    
    run = wandb.init(project='radar_images',
                    entity='vishnupk', 
                    name=run_name, 
                    tags='final',
                    dir='/scratch/vishnupk/wandb', 
                    job_type='radar_images')
    
    # open the mesonet file 
    args.mes_file_path = f'{args.mes_file_path}/{args.year}/radar_{args.station}.nc'
    df = xr.open_dataset(args.mes_file_path, engine='netcdf4').to_dataframe() 
    lat = df['lat'][0] 
    lon = df['lon'][0] 
    station = df['station'][0]
    
    # create a mesh for the data (can manage the resolution by changing the number of pixels you want per lat/lon change)  
    lats, lons = np.meshgrid(np.linspace(lat-0.2, lat+0.2, 16), np.linspace(lon-0.2, lon+0.2, 16)) 
    
    # Get radar name using the mesonet station info 
    radar = get_radar_name(station) 

    print(radar, station, lat, lon)

    # Read all available files for the day from NEXRAD archive
    files = sorted(glob.glob(f'{args.base_dir}/{args.year}/{args.month}/{args.day}/{radar}/*')) 
    length = 0
    i = 0
    
    for file in files:  
        i +=1 
        wandb.log({'progress': i/len(files)*100})
        wandb.log({'file': file})
        # check if numpy file for it already exists 
        name_exists = check_file_exists(file, station) 
        
        if not name_exists:
            print(f'Processing {file}')
            try:
                data = pyart.io.read_nexrad_archive(file)
            except:
                continue 
            
            #get filename 
            name, ind = get_nexrad_name(file) 

            comp_refl_list= []
            
            for lat,lon in zip(lats.flatten(), lons.flatten()):
                # Sometimes the data is not available for the location on the radar file and it throws an error 
                try:
                    refl = pyart.util.columnsect.get_field_location(data, lat, lon) 
                    val = refl.reflectivity.values
                    velocity = refl.velocity.values 
                    
                    #use np.pad to make the length of the data 14 
                    if len(velocity) < 14:
                        val = np.pad(val, (0, 14-len(val)), 'constant', constant_values=0)
                        velocity = np.pad(velocity, (0, 14-len(velocity)), 'constant', constant_values=0)
                        
                    elif len(val) > 14 or len(velocity) > 14:
                        val = val[:14]
                        velocity = velocity[:14]
                except:
                    val = np.zeros(14)
                    velocity = np.zeros(14)
                
                comp_refl_list.append(val)
                comp_refl_list.append(velocity)
                
            comp_refl_list = np.array(comp_refl_list) 
            # Reshape the data to 16x16x20? 3D data and save it Also include a notion of wind velocity in it 
            comp_refl_list = comp_refl_list.reshape(16,16,14*2)  # This is the reflectivity data for the meshgrid 
            data = comp_refl_list   
            save_name = name.split('/')[-1]
            print(name)
            
            check_and_make_dir(f'{args.outputpath}/{station}/{args.year}/{args.month}/{args.day}')
            
            np.save(f'{args.outputpath}/{station}/{args.year}/{args.month}/{args.day}/{save_name}.npy', comp_refl_list) 
        
        print(f'Processed {i}/{len(files)} files')
    print('Done') 
    run.finish()