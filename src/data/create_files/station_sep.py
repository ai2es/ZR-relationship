import xarray as xr
import os 
import wandb
import argparse

def create_parser():
    
    parser = argparse.ArgumentParser(description='Separate Radiometer Data.')
    
    parser.add_argument('--mesonet_path', type=str, default='/home/vishnupk/ai2es/vishnupk/NYSM/NYSM/archive/nysm/netcdf/proc/', help='Path to the mesonet data.')
    parser.add_argument('--year', type=str, default='2017', help='Year to separate the data for.')
    parser.add_argument('--outputpath', type=str, default='/home/vishnupk/ai2es/vishnupk/mesonet/stations/', help='output path for the separated data.')
    
    return parser.parse_args()


if __name__ == '__main__':
    
    args = create_parser()
    year = args.year 
    
    run = wandb.init(project='Create_datasets', 
            entity='vishnupk',
            name=f'Station Separation_{year}', 
            dir='/scratch/vishnupk/wandb', 
            job_type='Data Generation',
            )
    m_files = []


    print(f'Working on year {year}')
    for path, subdirs, files in os.walk(args.mesonet_path + year): # walk through the directory
        for name in files:
            if name.endswith('.nc'):
                m_files.append(os.path.join(path, name))
                
    mesonet = xr.open_mfdataset(sorted(m_files))
    stations = mesonet.station.data
    for station in stations:
        mesonet_station = mesonet.sel(station=station)
        mesonet_station.to_netcdf(f'/home/vishnupk/ai2es/vishnupk/mesonet/stations/{year}/{station}.nc')
        print(f'Saved {station} for year {year}')

    run.finish()