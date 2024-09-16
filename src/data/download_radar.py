import nexradaws   # Python package for downloading NEXRAD data
import argparse    # Python package for parsing command line arguments
import pandas as pd
import datetime
import re
import pytz
import pyart 
import warnings
warnings.filterwarnings("ignore")

def argparser():
    parser = argparse.ArgumentParser(description='Download NEXRAD data for a specified radar and date.') 
    parser.add_argument('--radar', type=str, default = None,  help='The 4-letter NEXRAD radar code') 
    parser.add_argument('--year', type=str, default=None, help='The year of the data') 
    parser.add_argument('--month', type=str, default = None, help='The month of the data') 
    parser.add_argument('--day', type=str, default = None, help='The day of the data') 
    parser.add_argument('--station', type=str, default = None, help='The 4-letter station code')
    parser.add_argument('--site_lat', type=float, default = None, help='The latitude of the station')
    parser.add_argument('--site_lon', type=float, default = None, help='The longitude of the station')
    
    args = parser.parse_args() 
    return args

def get_radar_name(mesonet_station):
    radar_meso_map = pd.read_csv('/home/vishnupk/ai2es/ZR-relationship/src/data/radar_meso_map.csv')
    radar = radar_meso_map[radar_meso_map['mesonet'] == mesonet_station].radar
    return radar 

def make_list_for_download(args):
    df = pd.read_pickle(f'/home/vishnupk/ai2es/vishnupk/mesonet/{args.station}_{args.year}{args.month}.pkl')
    rainy_days = df[df['precip_rate'] > 0]
    indexes = rainy_days.index
    args.site_lat = rainy_days['lat'].iloc[1]
    args.site_lon = rainy_days['lon'].iloc[1]
    radar_id = get_radar_name(args.station)
    awsConn = nexradaws.NexradAwsInterface() 
    eastern_timezone = pytz.timezone('UTC')
    download_scans =[]
    if type(radar_id) != str:
        radar_id = radar_id.to_list()[0]
    
    print(f'Getting radar data for {args.station} for the rainy days from {radar_id} radar')
    
    
    for index in indexes:
        dt1 = datetime.datetime.strptime(str(index), '%Y-%m-%d %H:%M:%S')
        delta = datetime.timedelta(minutes=10)
        start = eastern_timezone.localize(dt1 - delta)
        end = eastern_timezone.localize(dt1)
        print(start, end)
        try:
            radar_scans = awsConn.get_avail_scans_in_range(start, end, radar_id)
            print(radar_scans)

            if radar_scans[-1].filename[-3:] != 'MDM':
                radar_scans = radar_scans[-1]

            else :
                radar_scans = radar_scans[-2]
                
            download_scans.append(radar_scans)
        except:
            rainy_days.drop(index, inplace=True)
            print('No radar scans available')
        
    return download_scans, rainy_days

def download_radar_files(args, download_scans):
    awsConn = nexradaws.NexradAwsInterface()
    reflectivity = []
    results = awsConn.download(download_scans, '/home/vishnupk/ai2es/vishnupk/radar-cache/', keep_aws_folders=True)
    i = 0
    for scan in results.iter_success():
        i+= 1
        print(f' {i/len(download_scans)*100}% <---> {i}/{len(download_scans)} scans downloaded successfully')
        radar = scan.open_pyart()
        radar_ds = pyart.util.columnsect.get_field_location(radar, args.site_lat, args.site_lon)
        rf = radar_ds['reflectivity'].data
        reflectivity.append(rf.tolist())
    
    
    return reflectivity


if __name__ == '__main__':
    
    args = argparser()
    
    # Add 0 to the month if it is a single digit 
    if len(args.month) != 2:
        args.month = '0' + args.month
    
    download_scans, rainy_days = make_list_for_download(args)
    reflectivity = download_radar_files(args, download_scans)
    rainy_days['reflectivity'] = reflectivity
    rainy_days.to_pickle(f'/home/vishnupk/ai2es/vishnupk/mesonet/{args.station}_{args.year}{args.month}_radar.pkl')
    print('Radar data downloaded and saved in the mesonet folder')
    
# base_path = '/ourdisk/hpc/ai2es/vishnupk/radar/NEXRAD'

# # Create a connection to the NEXRAD server
# conn = nexradaws.NexradAwsInterface()


# location = f'{base_path}/{args.radar}/{args.year}/{args.month}/{args.day}/'

# print(location) 
# # conn = nexradaws.NexradAwsInterface()  # Create a connection to the NEXRAD server 
# radars = []

# # scans = conn.get_avail_scans('2021','01', '01','KBGM')  # Get a list of scans for the specified radar and date

# # for scan in scans:  # Loop through the list of scans
# #     print(scan)  # Print the scan information
# #     conn.download(scan,location)  # Download the scan data to the temporary directory