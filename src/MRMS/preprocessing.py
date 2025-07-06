from math import e
import xarray as xr
import argparse


def parse_args(): 
    """
    Parse command line arguments for the script.

    Returns
    -------
    argparse.Namespace
        Parsed command line arguments.
    """
    parser = argparse.ArgumentParser(description="Preprocess MRMS data from grib files.")
    ## PATH ARGS 
    parser.add_argument('--directory', type=str, default='/ourdisk/hpc/ai2es/datasets/MRMS/', help='Directory containing MRMS grib files.')
    parser.add_argument('--pattern', type=str, default='*.grib2', help='Pattern to match MRMS grib files (default: *.grib2).')
    
    ## TIME ARGS 
    parser.add_argument('--year', type=str, required=True, help='Year of the MRMS data to process.')
    parser.add_argument('--month', type=str, required=True, help='Month of the MRMS data to process.')
    parser.add_argument('--day', type=int, required=True, help='Day of the MRMS data to process.')

    ## VARIABLE ARGS 
    parser.add_argument('--variable', type=str, default='MergedReflectivityQCComposite_00.50', help='Comma-separated list of variables to process (default: MergedReflectivityQCComposite_00.50).')

    ## SAVE FILE ARGS 
    parser.add_argument('--output', type=str, default = '/home/vishnupk/ai2es/vishnupk/MRMS/processed/', help='Output file path for the processed netCDF dataset.') 
    return parser.parse_args() 




def preprocess_mrms_data(ds: xr.Dataset) -> xr.Dataset:
    """
    Preprocess MRMS data by renaming variables and converting units.

    Parameters
    ----------
    ds : xr.Dataset
        The input data after reading from the MRMS dataset from grib files. 

    Returns
    -------
    xr.Dataset
        The preprocessed dataset with renamed variables and converted units.
    """
    # Rename variables
    ds = ds.rename({
            'unknown': 'reflectivity',
    })    

    return ds 

def create_xarray_dataset(files: list) -> xr.Dataset:
    """
    Read multiple MRMS files and combine them into a single xarray Dataset.

    Parameters
    ----------
    files : list
        List of file paths to the MRMS data files.

    Returns
    -------
    xr.Dataset
        Combined xarray Dataset containing all the data from the input files.
    """
    ds = xr.open_mfdataset(files, engine='cfgrib',concat_dim='time', combine='nested', chunks = 'auto')

    ########## HARDCODED BOUNDING BOX FOR NY STATE ########## 
    ################ NOT RECOMMENDED ########################
    # NY State bounding box as per shape file -79.76259, -71.77749,  45.01586, 40.47658
    min_lat = 40.47658 
    max_lat = 45.01586 

    min_lon = -79.76259 + 360
    max_lon = -71.77749 + 360

    data = ds.sel(
        longitude=slice(min_lon, max_lon),
        latitude=slice(45.01586, 40.47658), 
    )
    ##########################################################

    return preprocess_mrms_data(data)


def locate_files(directory: str, pattern: str) -> list:
    """
    Locate files in a directory matching a specific pattern.

    Parameters
    ----------
    directory : str
        The directory to search for files.
    pattern : str
        The pattern to match files (e.g., '*.grib2').

    Returns
    -------
    list
        List of file paths that match the pattern.
    """
    import glob
    import os

    search_path = os.path.join(directory, pattern)
    return glob.glob(search_path)

def reduce_files(files: list) -> list:
    """
    Reduce the list of files to a manageable number.

    Parameters
    ----------
    files : list
        List of file paths to reduce.

    Returns
    -------
    list
        Reduced list of file paths.
    """
    # We will select the time closest to 5 minutes past the hour and increment for every 10 minutes from there on 
    files.sort()  # Sort files to ensure consistent ordering 
    if len(files) == 0:
        return [] 
    
    return files[2::5]  # Select every 5th file (assuming files are 2 minutes apart) and start from the 2nd file (4th minute). closest to 5 minutes past the hour. 


if __name__ == "__main__": 

    print('Starting program Execution...') 
    # Parse command line arguments
    args = parse_args()

    # Convert day to zero-padded string 
    args.day = f"{args.day:02d}"  # Ensure day is two digits 

    directory = args.directory + args.year + '/' + args.year + args.month + args.day + '/' + args.variable + '/' + 'compressed' + '/'
    print(f"Directory: {directory}") 
    pattern = args.pattern 
    
    # Locate and reduce files 
    files = locate_files(directory, pattern)
    print(f"Found {len(files)} files matching the pattern '{pattern}' in directory '{directory}'.")
    reduced_files = reduce_files(files)
    print(f"Found {len(reduced_files)} files to process.")


    if not reduced_files:
        print("No files found or reduced to process.")
        exit(1) 

    # Create xarray dataset from the reduced files 
    print("Creating xarray dataset from the files...") 
    ds = create_xarray_dataset(reduced_files)
    print(ds)

    # Save the dataset to a netCDF file
    output_file = args.output + args.year + '/' + args.year + args.month + args.day + '.nc'
    output_file = output_file.replace('//', '/')  # Ensure no double slashes in the path 


    print(f"Saving dataset to {output_file}...")
    ds.to_netcdf(output_file)