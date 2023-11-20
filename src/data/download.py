import argparse
import pyart
import fsspec
from metpy.plots import USCOUNTIES
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import warnings

warnings.filterwarnings("ignore")

# Create an argument parser
parser = argparse.ArgumentParser(description='Data Downloader')

# Add arguments for year, month, day, and location
parser.add_argument('--year', type=int, help='Year of the data')
parser.add_argument('--month', type=int, help='Month of the data')
parser.add_argument('--day', type=int, help='Day of the data')
parser.add_argument('--location', type=str, help='Location of the data')

# Parse the command line arguments
args = parser.parse_args()

# Construct the file path based on the arguments
file_path = f"s3://noaa-nexrad-level2/{args.year:04d}/{args.month:02d}/{args.day:02d}/{args.location}/{args.location}{args.year:04d}{args.month:02d}{args.day:02d}_20*"

fs = fsspec.filesystem("s3", anon=True)
files = sorted(fs.glob(file_path))
print(files)
