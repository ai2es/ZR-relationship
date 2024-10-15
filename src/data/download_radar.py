# This is a standalone script that downloads radar data from the NEXRAD archive. 
# It is not used in the main pipeline, but is included here for reference. 

import os
import nexradaws.resources
import nexradaws.resources.awsnexradfile
import datetime 
import nexradaws
from datetime import datetime, timedelta
import xarray as xr 
import wandb
import argparse 

def create_parser():
    '''
    This function will help create the parser for the command line arguments. 
    '''
    parser = argparse.ArgumentParser(description='Download radar data for a year', fromfile_prefix_chars='@')
    
    # Basic Arguments for what to run in the model. 
    
    parser.add_argument('--year', type=str, default = '2016', help='Year to run the model for.')
    
    return parser.parse_args()
def get_mesonet_files(year):
    mesonet_files = []
    
    for root, dirs, files in os.walk(f'/home/vishnupk/ai2es/vishnupk/mesonet/radar/{year}/'):
        for file in files:
            if file.endswith('.nc'):
                mesonet_files.append(file)
                
    return mesonet_files

def get_radar_files(mesonet_files, year):
    
    i = 1
    for file in mesonet_files:
        radar_files = []
        print(f'{i}/{len(mesonet_files)}')
        print(f'Opening {file} ...')
        ds = xr.open_dataset(f'/home/vishnupk/ai2es/vishnupk/mesonet/radar/{year}/{file}')
        radar_files.append(ds.reflectivity.data)
        radar_files = list(radar_files)
        check_file_exists_and_download(radar_files) 
        i+=1
  
    return None

def download_radar_files(files):
    
    # Check if the files already exist in the cache 
    
    # for file in files: 
    #     if os.path.exists(f'/home/vishnupk/ai2es/vishnupk/radar-cache/{file}'):
    #         files.remove(file)
    
    nexrad = nexradaws.NexradAwsInterface() 
    results = nexrad.download(files, basepath='/home/vishnupk/ai2es/vishnupk/radar-cache', keep_aws_folders=True, threads=10)
    
    return results

def make_AWSNEXRADFile(files):
    new_files = [] 
    conn = nexradaws.NexradAwsInterface()
    # Add tqdm progress bar
    
    for file in files: 
        name = file.split('/')[-1] 
        date = name.split('_')[0][4:] + name.split('_')[1] 
        radar = name.split('_')[0][0:4]
        start_time = datetime.strptime(date, '%Y%m%d%H%M%S')
        end_time = start_time + timedelta(seconds = 5)
        start_time = start_time - timedelta(seconds = 5) 
        try:
            scans = conn.get_avail_scans_in_range(start_time, end_time, radar) 
            new_files.append(scans[-1])
            # results = conn.download(scans, basepath='/home/vishnupk/ai2es/vishnupk/radar-cache', keep_aws_folders=True)
            
        except:
            print(f'No data available for {file}')
            start_time = start_time - timedelta(seconds = 30)
            end_time = end_time + timedelta(seconds = 30)
            try:
                scans = conn.get_avail_scans_in_range(start_time, end_time, radar)
                results = conn.download(scans, basepath='/home/vishnupk/ai2es/vishnupk/radar-cache', keep_aws_folders=True)
            except: 
                print(f'No data available for {file} even after extending the time range')
                continue

    return new_files

def check_file_exists_and_download(files):
    import fsspec 
    # Download the files from the s3 bucket 
    fs = fsspec.filesystem("s3", anon=True) 
    for list_of_files in files:
        # Check for duplicates in list_of_files 
        
        list_of_files = list(set(list_of_files))
        # Sort the list for easier debugging 
        
        list_of_files = sorted(list_of_files)
        
        for file in list_of_files:
            file_name = file.split('/')
            file_path = file_name[1:]
            file_name = '/'.join(file_path) 
            if not os.path.exists(f'/home/vishnupk/ai2es/vishnupk/radar-cache/{file_name}'):
                print(f'Downloading {file} ...')
                fs.get(file, f'/home/vishnupk/ai2es/vishnupk/radar-cache/{file_name}')
                # new_files.append(file)
            else:
                 #print(f'{file} already exists in cache. Skipping Download ...')
                 pass 
            
    return None

if __name__ == '__main__':
    
    # walk the directory and extract filenames for each radar file from the mesonet archive
    # manually setting year since the script will only be run once for a year's worth of data download
    
    args = create_parser() 
    
    year = args.year
    
    run = wandb.init(project='radar_data', 
                     entity='vishnupk',
                     name=f'check_{year}', 
                     dir='/scratch/vishnupk/wandb', 
                     job_type='data_download',
                     tags=['radar', 'data_download', 'mesonet', 'nexrad']
                     )
    
  
    
    print('Reading mesonet files ...')
    mesonet_files = get_mesonet_files(year)
    radar_files = get_radar_files(mesonet_files, year)
    
    run.finish()
    print('Done!')

    