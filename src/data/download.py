import argparse
import pyart
import fsspec
from metpy.plots import USCOUNTIES
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import warnings
import pandas as pd
import os

warnings.filterwarnings("ignore")

def create_parser():
    '''
    Create argument parser
    '''
    # Create an argument parser
    parser = argparse.ArgumentParser(description='Data Downloader', fromfile_prefix_chars='@')

    # Add arguments for year, month, day, and location
    parser.add_argument('--year', type=int, help='Year of the data')
    parser.add_argument('--month', type=int, help='Month of the data')
    parser.add_argument('--day', type=int, help='Day of the data')
    parser.add_argument('--location', type=str, help='Location of the data')

    return parser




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
    

if __name__ == "__main__":

    args = create_parser().parse_args()
    execute_exp(args)