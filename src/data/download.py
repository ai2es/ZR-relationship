import argparse
import pickle
import sys
sys.path.append('../')
import pyart
import fsspec
from metpy.plots import USCOUNTIES
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import warnings
import pandas as pd
import os
import glob
import netCDF4 as nc
import geopy.distance as distance
from parser import create_parser
from datetime import datetime

warnings.filterwarnings("ignore")

# def create_parser():
#     '''
#     Create argument parser
#     '''
#     # Create an argument parser
#     parser = argparse.ArgumentParser(description='Data Downloader', fromfile_prefix_chars='@')

#     # Add arguments for year, month, day, and location
#     parser.add_argument('--year', type=int, help='Year of the data')
#     parser.add_argument('--month', type=int, help='Month of the data')
#     parser.add_argument('--day', type=int, help='Day of the data')
#     parser.add_argument('--location', type=str, help='Location of the data')

#     return parser


def return_filenames(args = None):
    '''
    Return the filenames of the data files to be downloaded
    '''
    
    if args is None:
        # parse the command line arguments
        args = create_parser().parse_args()
    # Print the arguments
    print(args)

    # Construct the file path based on the arguments
    file_path = f"s3://noaa-nexrad-level2/{args.year:04d}/{args.month:02d}/{args.day:02d}/{args.location}/{args.location}{args.year:04d}{args.month:02d}{args.day:02d}_{args.hour}*" # .format(args.year, args.month, args.day, args.location, args.location, args.year, args.month, args.day)
    print(file_path)
    
    # Connect to the S3 bucket and get the list of files in the path specified.
    fs = fsspec.filesystem("s3", anon=True)
    files = sorted(fs.glob(file_path))
    files = [file for file in files if "MDM" not in file]  # Remove files containing "mdm" in their name
    print(" There are " + str(len(files)) + " files for the specified date and time.")
    
    return files

def get_precip_files(args = None):
    """
    Return the filenames of the data files from the mesonet precip data. 
    This data contains 5M precipitation values for a particular location. (Not the radar data)
    These files are in netcdf format and are stored in OURDISK at OU. 
    """
    
    # print(args)
    # args = args or create_parser().parse_args()
    
    files = []
    file_path = f"/ourdisk/hpc/ai2es/datasets/auto_archive_notyet/NYSM/archive/nysm/netcdf/proc/{args.year:04d}/{args.month:02d}/*{args.day:02d}.nc"
    for name in glob.glob(file_path):
        # print(name)
        files.append(name)

    return files 

def getRadarData(filename):
    return pyart.io.read_nexrad_archive(f's3://{filename}')

def getMesonetData(filename):
    return nc.Dataset(filename)

def getHMS(t):
    return int(datetime.utcfromtimestamp(t).strftime('%H%M%S'))

def getTimeString(t):
    return datetime.utcfromtimestamp(t).strftime('%Y%m%d_%H%M%S')

def getClosestRadarLocation(args, lon, lat):
    """
    This function returns the closest radar location to the mesonet location. 
    """
    # Get the lat and lon of the mesonet location
    mesonet_lat = lat
    mesonet_lon = lon
    
    # Get the lat and lon of the radar locations
    with open('/home/vishnupk/ai2es/ZR-relationship/src/data/radar_locations.pkl', 'rb') as f:
        radar_locations = pickle.load(f)
    
    radar_lats = radar_locations['latitudes']
    radar_lons = radar_locations['longitudes']
    
    # Calculate the distance between the mesonet location and the radar locations
    distances = []
    for i in range(len(radar_lats)):
        radar_lat = radar_lats[i]
        radar_lon = radar_lons[i]
        distances.append(distance.distance((mesonet_lat, mesonet_lon), (radar_lat, radar_lon)).km)
    
    # Get the index of the radar location with the minimum distance
    min_index = distances.index(min(distances))
    
    # Return the name of the radar location
    return radar_locations['locations'][min_index]

def execute_exp(args = None):
    if args is None:
        # parse the command line arguments
        args = create_parser().parse_args()
    # Print the arguments
    print(args)

    # Construct the file path based on the arguments
    file_path = f"s3://noaa-nexrad-level2/{args.year:04d}/{args.month:02d}/{args.day:02d}/{args.location}/{args.location}{args.year:04d}{args.month:02d}{args.day:02d}*" # .format(args.year, args.month, args.day, args.location, args.location, args.year, args.month, args.day)
    print(file_path)

    # Create the directory path if it doesn't exist
    base_dir = "/ourdisk/hpc/ai2es/vishnupk/radar/trial"
    date_str = f"{args.location}/{args.year:04d}/{args.month:02d}/{args.day:02d}"
    output_dir = os.path.join(base_dir, date_str)
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, f"{args.location}{args.year:04d}{args.month:02d}{args.day:02d}.csv")

    # Check if the output file already exists
    if os.path.exists(output_file):
        print("Output file already exists. Skipping the experiment.")
    else:
            #create an empty pandas dataframe to store the data from the files
        df = pd.DataFrame(columns=['name','reflectivity', 'velocity'])

        fs = fsspec.filesystem("s3", anon=True)
        files = sorted(fs.glob(file_path))
        files = [file for file in files if "MDM" not in file]  # Remove files containing "mdm" in their name
        print(len(files))

        counter = 0
        # Loop over the files and read each one
        for file in files:
            counter += 1
            radar = pyart.io.read_nexrad_archive(f's3://{file}')
            # Append the data from the file to the dataframe
            df = df.append({'name': file, 'reflectivity': radar.fields['reflectivity']['data'], 'velocity': radar.fields['velocity']['data']}, ignore_index=True)
            print(f"{counter/len(files)*100:.2f} %")

        # Save the dataframe to a csv file in the specified path
        df.to_csv(output_file, index=False)
    


# def build_data(args):
#     """
#     This function builds the data for the given date and a mesonet location.
#     """
    
#     # Get the precipitation data from the mesonet files for the specified date. 
    
#     files = get_precip_files(args)
#     if len(files) == 0:
#         print("No files found for the given date.")
#         return None
#     elif (len(files) == 1):
#         print("Only one day's data is requested")
#         precip = nc.Dataset(files[0])
#     else:
#         print("Multiple days data is requested")
#         print("Still need to implement this.")
#         return None
    
#     precip['station'][:].index(args.mesonet_location)
    
#     return data 


if __name__ == "__main__":

    args = create_parser().parse_args()
    execute_exp(args)