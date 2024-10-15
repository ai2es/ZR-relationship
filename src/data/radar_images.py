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
    file = file.split('/')[-1]  
    def_path = f'{base}/{station}/{file}.npy' 
    return os.path.exists(def_path) 

def get_radar_name(mesonet_station):
    radar_meso_map = pd.read_csv('/home/vishnupk/ai2es/ZR-relationship/src/data/radar_meso_map.csv')
    # print(radar_meso_map.head())
    name_df = radar_meso_map[radar_meso_map['mesonet'] == mesonet_station]
    radar = name_df['radar'].values
    return radar[0]

def create_parser():
    
    parser = argparse.ArgumentParser(description='Add radar data to the mesonet data.', fromfile_prefix_chars='@')
    
    # Time data 
    parser.add_argument('--year', type=str, default = '2021', help='Year to run the data extraction for.')
    parser.add_argument('--month', type=str, default = '01', help='Month to run the data extraction for.')
    parser.add_argument('--day', type=str, default = '01', help='Day to run the data extraction for.')
    
    # Directories 
    parser.add_argument('--base_dir', type=str, default = '/home/vishnupk/ai2es/vishnupk/radar-cache', help='Base directory for the radar cache files.')
    parser.add_argument('--outputpath', type=str, default = '/home/vishnupk/ai2es/vishnupk/mesonet/radar_images', help='Output path for the radar images data.')
    parser.add_argument('--mes_file', type=str, default = '/home/vishnupk/ai2es/vishnupk/mesonet/radar/2021/radar_BRON.nc', help='Mesonet file to get the lat and lon.')
    
    return parser.parse_args()

if __name__ == '__main__':
    
    args = create_parser()
    
    # CHECK ARGS (Day and month should be 2 digits)
    
    if len(args.day) == 1: 
        args.day = '0' + args.day 
    if len(args.month) == 1: 
        args.month = '0' + args.month 
    
    print(args)
    
    combined = args.mes_file.split('/')[-1]
    run_name = f'{combined}_{args.year}-{args.month}-{args.day}' 
    
    run = wandb.init(project='radar_images',
                     entity='vishnupk', 
                     name=run_name, 
                     dir='/scratch/vishnupk/wandb', 
                     job_type='radar_images')
     
    # open the mesonet file 
    df = xr.open_dataset(args.mes_file).to_dataframe() 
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
    
    i = 0
    for file in files: 
        
        i +=1 
        
        wandb.log({'progress': i/len(files)*100})
        wandb.log({'file': file})
        # check if numpy file for it already exists 
        name_exists = check_file_exists(file, station) 
        
        if not name_exists:
            print(f'Processing {file}')
            data = pyart.io.read_nexrad_archive(file)
            
            #get filename 
            name, ind = get_nexrad_name(file) 
            

            comp_refl_list= [] 
            for lat,lon in zip(lats.flatten(), lons.flatten()):
                # Sometimes the data is not available for the location on the radar file and it throws an error 
                try:
                    refl = pyart.util.columnsect.get_field_location(data, lat, lon) 
                    val = np.nanmax(refl.reflectivity.values)
                except:
                    val = np.nan
                    
                comp_refl_list.append(val)
                
            comp_refl_list = np.array(comp_refl_list) 
            comp_refl_list = comp_refl_list.reshape(16,16)  # This is the reflectivity data for the meshgrid 
            save_name = name.split('/')[-1]
            print(name)
            np.save(f'{args.outputpath}/{station}/{args.year}/{args.month}/{args.day}/{save_name}.npy', comp_refl_list) 
        
        print(f'Processed {i}/{len(files)} files')
    print('Done') 
    run.finish()