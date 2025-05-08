from ast import parse
import glob 
import xarray as xr
import argparse 

def create_parser():
    
    parser = argparse.ArgumentParser(description='Separate Radiometer Data.')
    
    parser.add_argument('--radiometer_path', type=str, default='/ourdisk/hpc/ai2es/nys_mesonet/netcdf/proc-range', help='Path to the radiometer data.')
    parser.add_argument('--year', type=str, default='2017', help='Year to separate the data for.')
    parser.add_argument('--outputpath', type=str, default='/home/vishnupk/ai2es/vishnupk/mesonet/radiometer', help='output path for the separated data.')
    
    return parser.parse_args()


if __name__ == '__main__':
    
    args = create_parser() 
    
    radiometer_files = []
    
    for month in ['01', '02', '03', '04', '05', '06', '07', '08', '09', '10', '11', '12']:
        radiometer_files.append(sorted(glob.glob(f'{args.radiometer_path}/{args.year}/{month}/*.nc')))
    
    radiometer_files = [item for sublist in radiometer_files for item in sublist] 
    radiometer_files = sorted(radiometer_files)
    radiometer_Data = xr.open_mfdataset(radiometer_files)
    stations = radiometer_Data.station.data
    
    for station in stations:
        radiometer_station = radiometer_Data.sel(station=station)
        radiometer_station.to_netcdf(f'{args.outputpath}/{args.year}/{station}.nc')
        print(f'Saved {station} for year {args.year}')
