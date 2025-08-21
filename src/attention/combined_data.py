import xarray as xr 
import numpy as np 
import glob 
import os 
import argparse
import wandb


def preprocess_mesonet(data):

    # Fill Nans with 0 
    data = data.fillna(0) 

    # add time encoding 
    data = data.assign(
            sin_time_of_day=(np.sin(2 * np.pi * data.time_5M.dt.hour / 24)).chunk({'time_5M': 1000}),
            cos_time_of_day=(np.cos(2 * np.pi * data.time_5M.dt.hour / 24)).chunk({'time_5M': 1000}),
            sin_day_of_year=(np.sin(2 * np.pi * data.time_5M.dt.dayofyear / 365)).chunk({'time_5M': 1000}),
            cos_day_of_year=(np.cos(2 * np.pi * data.time_5M.dt.dayofyear / 365)).chunk({'time_5M': 1000}),
        )
    
    
    # Compute precipitation rate 
    data['precip_rate'] = data['precip'].diff(dim='time_5M')
    data['precip_rate'] = data['precip_rate'].where(data['precip_rate'] >= 0, 0)  # Set negative values to 0
    data['precip_rate'] = data['precip_rate'].fillna(0)  # Fill NaNs with 0 
    data['precip_rate'] = data['precip_rate'] * 12 # Convert to mm/hr 
    data['precip_rate'] = data['precip_rate'].chunk({'time_5M': 1000})  # Chunk the data for parallel processing

    return data 

def add_radiometer_features(data):

    # get all the stations that have prof in the name 
    prof_stations = [s for s in data.station.values if 'PROF' in s] 

    # remove prof_ from the prof_stations 
    stations = [s.replace('PROF_', '') for s in prof_stations] 

    # if the name is ALBA replace it with VOOR and so on  (station name change)
    stations = ['VOOR' if s == 'ALBA' else s for s in stations] 
    stations = ['VOOR' if s == 'ALB2' else s for s in stations]
    stations = ['SOUT' if s == 'EHAM' else s for s in stations]
    stations = ['ONTA' if s == 'WEBS' else s for s in stations]


    combined_data = data 
    combined_data = combined_data.drop_sel(station = prof_stations) 
    combined_data = combined_data.drop_sel(station = stations) 
    # get the data for those stations
    for i, s in enumerate(stations):
        print(f'Adding {s} data')
        sample = data.sel(station= s).combine_first(data.sel(station=prof_stations[i])) 
        sample['lat'] = data.sel(station= s).lat
        sample['lon'] = data.sel(station= s).lon
        sample['elev'] = data.sel(station= s).elev
        sample['station'] = s
        sample['station'].attrs['long_name'] = 'Station Name'
        sample = sample.set_coords('station')
        sample.expand_dims('station') 
        combined_data = xr.concat([combined_data, sample], dim='station') 

    return combined_data


if __name__ == '__main__':
    # Define the paths to the data files

    wandb.init(project="NYSM", entity="vishnupk", name="combine_mesonet_radiometer")

    parser = argparse.ArgumentParser(description='Combine Mesonet and Radiometer data')
    parser.add_argument('--year', type=str, default='2020', help='Year of the data')
    parser.add_argument('--month', type=str, default='03', help='Month of the data')
    args = parser.parse_args()
    year = args.year
    if int(args.month) > 9:
        month = str(args.month)
    else:
        month = '0' + str(args.month)
    
    # year = '2020'
    # month = '03'

    # MESONET
    mesonet_files = f'/ourdisk/hpc/ai2es/vishnupk/NYSM/NYSM/archive/nysm/netcdf/proc/{args.year}/{month}/*.nc'
    # mesonet_files = f'/home/pk/data/mesonet/{year}/{month}/*.nc'
    mesonet_files = sorted(glob.glob(mesonet_files)) 
    print(mesonet_files)

    # RADIOMETER
    radiometer_files = f'/ourdisk/hpc/ai2es/vishnupk/NYSM/NYSM/archive/profiler/netcdf/proc-range/{args.year}/{month}/*.nc'
    # radiometer_files = f'/home/pk/data/radiometer/{year}/{month}/*.nc' 
    radiometer_files = sorted(glob.glob(radiometer_files)) 
    print(radiometer_files)


    # OUTPATH
    out_path = f'/ourdisk/hpc/ai2es/vishnupk/mesonet/combined/{args.year}/{args.year}{month}_combined.nc'
   
    # LOAD DATA 
    mesonet = xr.open_mfdataset(mesonet_files, combine='by_coords', chunks={'time': 10}, preprocess=preprocess_mesonet)  
    print('Mesonet data loaded') 

    radiometer = xr.open_mfdataset(radiometer_files, combine='by_coords', chunks={'time': 10})
    print('Radiometer data loaded') 
    
    mesonet = mesonet.interp(time_5M=radiometer.time, method='nearest', kwargs={'fill_value': 'extrapolate'})
    print('Mesonet data interpolated')
    
    # combine the two datasets 
    combined = xr.merge([mesonet,radiometer])
    print('Data combined')
    
    combined = combined.drop_vars('time_5M')
    print('Dropped time_5M variable') 
    
    new_combined = add_radiometer_features(combined)
    print('Added radiometer features')
    
    # check if file alreay exists 
    if os.path.exists(out_path):
        print('File already exists, skip saving ... ')
    else:
        # save the combined data
        print('Saving combined data')
        new_combined.to_netcdf(out_path)
        print('Combined data saved')


    # create a txt file at outpath to signal the execution is complete
    with open(out_path.replace('.nc', '.txt'), 'w') as f:
        f.write('Execution complete')
    print('Execution complete file created')
    
    # Close the datasets
    mesonet.close()
    radiometer.close()
    new_combined.close()
    combined.close()
    print('Datasets closed')


    # Exit the script
    print('Script finished')
    exit(0)