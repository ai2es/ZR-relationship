import os
import time
import numpy as np
import xarray as xr
import tensorflow as tf
from datetime import datetime

class DatasetLoader:

    def __init__(self, args):
        """
        Initialize the DatasetLoader with the provided arguments.
        """
        self.args = args
        self.data_dir = args.data_dir
        self.radar_path = args.radar_path
        self.mesonet_path = args.mesonet_path
        self.radiometer_path = args.radiometer_path
        self.start_time = datetime.strptime(args.start_time, '%Y-%m-%d %H:%M:%S')
        self.end_time = datetime.strptime(args.end_time, '%Y-%m-%d %H:%M:%S')
        self.station_list = args.station_list

    def load_station_data(self, station):
        """
        Load data for a specific station, preprocess it, and return the xarray dataset.
        """
        # Generate file paths for the station
        years = range(self.start_time.year, self.end_time.year + 1)
        file_paths = [f"{self.mesonet_path}{year}/radar_{station}.nc" for year in years]

        # Filter valid file paths
        valid_paths = [path for path in file_paths if os.path.exists(path)]
        if not valid_paths:
            raise ValueError(f"No valid data files found for station {station}.")

        # Load data using xarray
        data = xr.open_mfdataset(valid_paths, combine='by_coords', chunks= 'auto', parallel=True) 
        data = data.sel(time_5M=slice(self.start_time, self.end_time))

        # Add radiometer data 

        # Add time-based features
        data = self.add_time_features(data)

        return data

    def add_time_features(self, data):
        """
        Add time-based features (sin/cos encoding) to the dataset.
        """
        data = data.assign(
            sin_time_of_day=np.sin(2 * np.pi * data.time_5M.dt.hour / 24),
            cos_time_of_day=np.cos(2 * np.pi * data.time_5M.dt.hour / 24),
            sin_day_of_year=np.sin(2 * np.pi * data.time_5M.dt.dayofyear / 365),
            cos_day_of_year=np.cos(2 * np.pi * data.time_5M.dt.dayofyear / 365),
        )
        return data

    def add_precip_rate_avg(self, data):
        """
        Add precipitation rate in mm/hr to the dataset, computed over hourly intervals.
        Handles daily rainfall reset at 12am to avoid invalid values.
        """

        # Shift by 12 time steps (1 hour)
        prev_precip = data.precip_total.shift(time_5M=12)

        # Compute raw difference
        precip_diff = data.precip_total - prev_precip

        # Detect resets (end of the day)
        resets = precip_diff < 0

        # If a reset is detected, use current precip value instead
        corrected_precip = xr.where(resets, data.precip_total, precip_diff)

        # Ensure no negative values
        precip_rate = corrected_precip.clip(min=0)

        # if precip_rate is nan, set it to 0 (last few examples)
        precip_rate = xr.where(np.isnan(precip_rate), 0, precip_rate) 

        return data.assign(precip_rate=precip_rate)

    def add_precip_rate(self, data):
        """
        Add precipitation rate in mm/hr to the dataset, computed over 5 min intervals.
        Handles daily rainfall reset at 12am to avoid invalid values.
        """
    
        prev_precip = data.precip_total.shift(time_5M=1)

        # Compute raw difference
        precip_diff = data.precip_total - prev_precip

        # Detect resets (end of the day)
        resets = precip_diff < 0

        # If a reset is detected, use current precip value instead
        corrected_precip = xr.where(resets, data.precip_total, precip_diff)

        # Ensure no negative values
        precip_rate = corrected_precip.clip(min=0)
        
        # Convert to mm/hr
        precip_rate = precip_rate * 12

        # if precip_rate is nan, set it to 0 (last few examples)
        precip_rate = xr.where(np.isnan(precip_rate), 0, precip_rate) 

        return data.assign(precip_rate=precip_rate)


    def build_tf_dataset(self, data):
        """
        Convert xarray data to a TensorFlow dataset.
        """
        data.load()  # Load the data into memory for easier processing of tf_dataset 

        # Convert xarray data to numpy
        data_array = data.to_array().transpose('time_5M', 'stationID', 'variable')

        # Randomly mask one station per example
        num_examples, num_stations, _ = data_array.shape
        random_station_indices = np.random.randint(0, num_stations, size=num_examples)

        # Extract target variable (precipitation rate)
        y = data_array[np.arange(num_examples), random_station_indices, -1]
        y = np.maximum(y, 0)  # Ensure no negative precipitation rates

        # Mask the selected station in the input data
        data_array[np.arange(num_examples), random_station_indices, :-1] = np.nan
        data_array = np.nan_to_num(data_array)

        # Prepare decoder inputs (latitude and longitude of the masked station)
        decoder_inputs = data_array[np.arange(num_examples), random_station_indices, :2]
        decoder_inputs = np.expand_dims(decoder_inputs, axis=1)

        # Prepare TensorFlow dataset
        inputs = {
            'encoder_inputs': data_array[:, :, :-1],
            'decoder_inputs': decoder_inputs,
        }
        labels = y
        tf_dataset = tf.data.Dataset.from_tensor_slices((inputs, labels))

        return tf_dataset

    def load_dataset(self):
        """
        Load and preprocess the dataset for all stations.
        """
        station_data = [self.load_station_data(station) for station in self.station_list]
        combined_data = xr.concat(station_data, dim='stationID')

        # Add precipitation rate
        combined_data = self.add_precip_rate(combined_data)

        # convert the var datatype to float32 or str for chunking and dask compatability
        for var in combined_data.data_vars:
            if combined_data[var].dtype == 'O': # object type
                try:
                    combined_data[var] = combined_data[var].astype('float32')
                except (ValueError, TypeError):
                    combined_data[var] = combined_data[var].astype('str')            


        # Build TensorFlow dataset
        tf_dataset = self.build_tf_dataset(combined_data)

        return tf_dataset
    
class DatasetLoaderV2:


    def __init__(self, args):
        """
        Initialize the DatasetLoader with the provided arguments.
        """
        self.args = args
        self.data_dir = args.data_dir
        self.radar_path = args.radar_path
        self.mesonet_path = args.mesonet_path
        self.radiometer_path = args.radiometer_path
        self.start_time = datetime.strptime(args.start_time, '%Y-%m-%d %H:%M:%S')
        self.end_time = datetime.strptime(args.end_time, '%Y-%m-%d %H:%M:%S')
        self.station_list = args.station_list
        self.batch_size = args.batch_size
        self.experiment_number = args.experiment_number
        self.save_dataset = args.save_dataset
        self.save_path = args.save_path 
    
    def load_station_data(self, station):
        """
        Load data for a specific station, preprocess it, and return the xarray dataset.
        """
        # Generate file paths for the station
        years = range(self.start_time.year, self.end_time.year + 1)
        file_paths = [f"{self.mesonet_path}{year}/radar_{station}.nc" for year in years]
        
        print('mesonet files :', file_paths)

        # Filter valid mesonet paths
        valid_mesonet_paths = [path for path in file_paths if os.path.exists(path)]
        if not valid_mesonet_paths:
            raise ValueError(f"No valid mesonet files found for station {station}.")
        
        # Load mesonet data lazily with chunking
        mesonet_data = xr.open_mfdataset(valid_mesonet_paths, combine='by_coords', parallel=True, chunks={'time_5M': 1000})
        mesonet_data = mesonet_data.sel(time_5M=slice(self.start_time, self.end_time))
        mesonet_data = self.add_time_features(mesonet_data)

        # add precip_rate to the mesonet data
        mesonet_data = self.add_precip_rate(mesonet_data)

        # drop str data variables for easy processing 
        mesonet_data = mesonet_data.drop_vars(['reflectivity', 'station', 'time'])

        rad_station = 'ALBA' if station == 'VOOR' else station

        radiometer_stations = {
            'ALBA', 'BUFF', 'EHAM', 'QUEE', 'STON', 'WANT', 
            'BELL', 'CHAZ', 'JORD', 'REDH', 'SUFF', 'WEBS', 
            'BRON', 'CLYM', 'OWEG', 'STAT', 'TUPP'
        }

        if station not in radiometer_stations:
            rad_station = 'ALBA'


        # radiometer paths 
        radiometer_files = [f"{self.radiometer_path}{year}/PROF_{rad_station}.nc" for year in years]
        print('radiometer files :', radiometer_files) 


        # Filter valid radiometer paths 
        valid_radiometer_paths = [path for path in radiometer_files if os.path.exists(path)]
        if not valid_radiometer_paths:
            raise ValueError(f"No valid radiometer files found for station {station}.")

        

        # Load radiometer data lazily with chunking
        radiometer_data = xr.open_mfdataset(valid_radiometer_paths, combine='by_coords', chunks={'time': 1000})
        radiometer_data = radiometer_data.sel(time=slice(self.start_time, self.end_time))

        # Drop unnecessary coordinates
        if 'station' in radiometer_data.coords:
            radiometer_data = radiometer_data.drop_vars('station')

        radiometer_data = radiometer_data.rename({'time': 'time_5M'})

        # Make the radiometer data zero-padded if station is not in radiometer stations
        if station not in radiometer_stations:
            if station == 'VOOR':
                pass
            else:
                radiometer_data = xr.zeros_like(radiometer_data) 
        
        # example = radiometer_data.isel(time_5M=0) 
        # for var in example.data_vars: 
        #     print(var, example[var].values) 

        # Compute mean along the 'range' dimension
        mean_radiometer_data = radiometer_data.mean(dim='range', skipna=True)
        mean_radiometer_data = mean_radiometer_data.rename({
            var: f"mean_{var}" for var in mean_radiometer_data.data_vars})
        
        # print("MEAN RADIOMETER DATA") 
        # example = mean_radiometer_data.isel(time_5M=0) 
        # for var in example.data_vars: 
        #     print(var, example[var].values) 
        

        # Compute std along the 'range' dimension
        std_radiometer_data = radiometer_data.std(dim='range', skipna=True)
        std_radiometer_data = std_radiometer_data.rename({
            var: f"std_{var}" for var in std_radiometer_data.data_vars})
        
        # Compute max along the 'range' dimension
        max_radiometer_data = radiometer_data.max(dim='range', skipna=True)
        max_radiometer_data = max_radiometer_data.rename({
            var: f"max_{var}" for var in max_radiometer_data.data_vars})
        
        # Compute min along the 'range' dimension
        min_radiometer_data = radiometer_data.min(dim='range', skipna=True)
        min_radiometer_data = min_radiometer_data.rename({
            var: f"min_{var}" for var in min_radiometer_data.data_vars})
        
        # merge all Radiometer data 
        radiometer_data = xr.merge([mean_radiometer_data, std_radiometer_data, max_radiometer_data, min_radiometer_data])

        # reindex the radiometer data to match the mesonet data 
        radiometer_data = radiometer_data.reindex(time_5M=mesonet_data.time_5M, method='nearest', fill_value=0)


        # Concatenate data lazily
        data = xr.merge([mesonet_data, radiometer_data])

        # Replace NaN values with 0 
        # data = data.fillna(0)

        return data
   
    def add_precip_rate(self, data):
        """
        Add precipitation rate in mm/hr to the dataset, computed over hourly intervals.
        Handles daily rainfall reset at 12am to avoid invalid values.
        """

        # Shift by 12 time steps (1 hour)
        prev_precip = data.precip_total.shift(time_5M=12)

        # Compute raw difference
        precip_diff = data.precip_total - prev_precip

        # Detect resets (end of the day)
        resets = precip_diff < 0

        # If a reset is detected, use current precip value instead
        corrected_precip = xr.where(resets, data.precip_total, precip_diff)

        # Ensure no negative values
        precip_rate = corrected_precip.clip(min=0)

        # if precip_rate is nan, set it to 0 (last few examples)
        precip_rate = xr.where(np.isnan(precip_rate), 0, precip_rate) 

        return data.assign(precip_rate=precip_rate)

    def add_time_features(self, data): 
        """
        Add time-based features (sin/cos encoding) to the dataset.
        """
        data = data.assign(
            sin_time_of_day=(np.sin(2 * np.pi * data.time_5M.dt.hour / 24)).chunk({'time_5M': 1000}),
            cos_time_of_day=(np.cos(2 * np.pi * data.time_5M.dt.hour / 24)).chunk({'time_5M': 1000}),
            sin_day_of_year=(np.sin(2 * np.pi * data.time_5M.dt.dayofyear / 365)).chunk({'time_5M': 1000}),
            cos_day_of_year=(np.cos(2 * np.pi * data.time_5M.dt.dayofyear / 365)).chunk({'time_5M': 1000}),
        )
        # Convert the dataset to a Dask array for lazy evaluation
        return data
    
    def build_tf_dataset(self, data):
        """
        Convert xarray data to a TensorFlow dataset.
        """

        # Make time the first dimension 
        data_array = data.transpose('time_5M', 'stationID')

        # Randomly mask one station per example
        num_examples, num_stations, _ = data_array.shape
        random_station_indices = np.random.randint(0, num_stations, size=num_examples)

        # Extract target variable (precipitation rate)
        y = data_array[np.arange(num_examples), random_station_indices, -1]
        y = np.maximum(y, 0)  # Ensure no negative precipitation rates

        # Mask the selected station in the input data
        data_array[np.arange(num_examples), random_station_indices, :-1] = np.nan
        data_array = np.nan_to_num(data_array)

        # Prepare decoder inputs (latitude and longitude of the masked station)
        decoder_inputs = data_array[np.arange(num_examples), random_station_indices, :2]
        decoder_inputs = np.expand_dims(decoder_inputs, axis=1)

        # Prepare TensorFlow dataset
        inputs = {
            'encoder_inputs': data_array[:, :, :-1],
            'decoder_inputs': decoder_inputs,
        }
        labels = y
        tf_dataset = tf.data.Dataset.from_tensor_slices((inputs, labels))

        return tf_dataset

    def build_tf_dataset_dask(self, data):
        """
        Convert xarray data to a TensorFlow dataset using Dask for lazy evaluation.
        """
        var_names = list(data.data_vars.keys())
        precip_rate_index = var_names.index('precip_rate')

        data_array = data.to_array().transpose('time_5M', 'stationID', 'variable') 
        dask_array = data_array.data

        num_examples, num_stations, num_features = dask_array.shape

        print("Examples, Stations, Features:") 
        print(num_examples, num_stations, num_features)
        
        def generator():
            for i in range(num_examples):
                print(f'Example {i+1}/{num_examples}') 

                example = dask_array[i].compute()
                
                print("Computed example")
                # Randomly mask one station
                random_index = np.random.randint(0, num_stations)
                y = example[random_index, precip_rate_index]
                decoder_inputs = example[random_index, :2] 

                # Drop precip_rate from the example 
                example = np.delete(example, precip_rate_index, axis=1)

                # Mask the selected station 
                example[random_index] = np.nan

                example = np.nan_to_num(example) 

                decoder_inputs = np.expand_dims(decoder_inputs, axis=0)
                yield {
                    'encoder_inputs': example,
                    'decoder_inputs': decoder_inputs
                }, y


        
        output_signature = (
            {
                'encoder_inputs': tf.TensorSpec(shape=(num_stations, num_features -1), dtype=tf.float32),
                'decoder_inputs': tf.TensorSpec(shape=(1, 2), dtype=tf.float32)
            },
            tf.TensorSpec(shape=(), dtype=tf.float32)
        )

        tf_dataset = tf.data.Dataset.from_generator(generator, output_signature=output_signature) 
    
        return tf_dataset

    def load_dataset(self):
        """
        Load and preprocess the dataset for all stations.
        """
        station_data = [self.load_station_data(station) for station in self.station_list]
        combined_data = xr.concat(station_data, dim='stationID')

        # # Add precipitation rate
        # combined_data = self.add_precip_rate(combined_data)

        # convert the var datatype to float32 or str for chunking and dask compatability
        # for var in combined_data.data_vars:
        #     if combined_data[var].dtype == 'O': # object type
        #         try:
        #             combined_data[var] = combined_data[var].astype('float32')
        #         except:
        #             combined_data[var] = combined_data[var].astype('str')            

        print('combined data, Now moving to build tf dataset')
        
        # build tf_dataset
        tf_dataset = self.build_tf_dataset_dask(combined_data) 

        # Save the dataset if specified
        if self.save_dataset:
            if not os.path.exists(self.save_path):
                os.makedirs(self.save_path)
            save_path = os.path.join(self.save_path, 'tf_dataset', str(self.experiment_number))
            tf_dataset.save(save_path)
            print(f"Dataset saved to {save_path}")

        return tf_dataset 

class DatasetLoaderV3:

    def __init__(self, args):
        """
        Initialize the DatasetLoader with the provided arguments.
        """
        self.args = args
        self.data_dir = args.data_dir
        self.radar_path = args.radar_path
        self.mesonet_path = args.mesonet_path
        self.radiometer_path = args.radiometer_path
        self.start_time = datetime.strptime(args.start_time, '%Y-%m-%d %H:%M:%S')
        self.end_time = datetime.strptime(args.end_time, '%Y-%m-%d %H:%M:%S')
        self.station_list = args.station_list
        self.batch_size = args.batch_size
        self.experiment_number = args.experiment_number
        self.save_dataset = args.save_dataset
        self.save_path = args.save_path 
    
    def load_station_data(self, station):
        """
        Load data for a specific station, preprocess it, and return the xarray dataset.
        """
        # Generate file paths for the station
        years = range(self.start_time.year, self.end_time.year + 1)
        file_paths = [f"{self.mesonet_path}{year}/radar_{station}.nc" for year in years]
        
        print('mesonet files :', file_paths)

        # Filter valid mesonet paths
        valid_mesonet_paths = [path for path in file_paths if os.path.exists(path)]
        if not valid_mesonet_paths:
            raise ValueError(f"No valid mesonet files found for station {station}.")
        
        # Load mesonet data lazily with chunking
        mesonet_data = xr.open_mfdataset(valid_mesonet_paths, combine='by_coords', chunks={'time_5M': 1000})
        mesonet_data = mesonet_data.sel(time_5M=slice(self.start_time, self.end_time))
        mesonet_data = self.add_time_features(mesonet_data)

        # add precip_rate to the mesonet data
        mesonet_data = self.add_precip_rate(mesonet_data)

        # drop str data variables for easy processing 
        mesonet_data = mesonet_data.drop_vars(['reflectivity', 'station', 'time'])

        rad_station = 'ALBA' if station == 'VOOR' else station

        radiometer_stations = {
            'ALBA', 'BUFF', 'EHAM', 'QUEE', 'STON', 'WANT', 
            'BELL', 'CHAZ', 'JORD', 'REDH', 'SUFF', 'WEBS', 
            'BRON', 'CLYM', 'OWEG', 'STAT', 'TUPP'
        }

        if station not in radiometer_stations:
            rad_station = 'ALBA'


        # radiometer paths 
        radiometer_files = [f"{self.radiometer_path}{year}/PROF_{rad_station}.nc" for year in years]
        print('radiometer files :', radiometer_files) 


        # Filter valid radiometer paths 
        valid_radiometer_paths = [path for path in radiometer_files if os.path.exists(path)]
        if not valid_radiometer_paths:
            raise ValueError(f"No valid radiometer files found for station {station}.")

        
        
        # Load radiometer data lazily with chunking
        radiometer_data = xr.open_mfdataset(valid_radiometer_paths, combine='by_coords', chunks={'time': 1000})
        radiometer_data = radiometer_data.sel(time=slice(self.start_time, self.end_time))

        # Drop unnecessary coordinates
        if 'station' in radiometer_data.coords:
            radiometer_data = radiometer_data.drop_vars('station')

        radiometer_data = radiometer_data.rename({'time': 'time_5M'})

        # Make the radiometer data zero-padded if station is not in radiometer stations
        if station not in radiometer_stations:
            if station == 'VOOR':
                pass
            else:
                radiometer_data = xr.zeros_like(radiometer_data) 
        
        # example = radiometer_data.isel(time_5M=0) 
        # for var in example.data_vars: 
        #     print(var, example[var].values) 

        #Index (time, range)

        # u --> (0, 25, 50 ... 10000)
        # 1 example (t)
        # mesonet (time)
        # radiometer (time, range) # extra info # VIL (scalar)
        # liquid profile (time, range) # extra info # VIL (scalar) [12 ,23 ,24, 25, [24,24], 23, ]
        # Compute mean along the 'range' dimension 
        # Implement a CNN for the data with range (TODO)
        mean_radiometer_data = radiometer_data.mean(dim='range', skipna=True)
        mean_radiometer_data = mean_radiometer_data.rename({
            var: f"mean_{var}" for var in mean_radiometer_data.data_vars})
        
        # print("MEAN RADIOMETER DATA") 
        # example = mean_radiometer_data.isel(time_5M=0) 
        # for var in example.data_vars: 
        #     print(var, example[var].values) 
        

        # Compute std along the 'range' dimension
        std_radiometer_data = radiometer_data.std(dim='range', skipna=True)
        std_radiometer_data = std_radiometer_data.rename({
            var: f"std_{var}" for var in std_radiometer_data.data_vars})
        
        # Compute max along the 'range' dimension
        max_radiometer_data = radiometer_data.max(dim='range', skipna=True)
        max_radiometer_data = max_radiometer_data.rename({
            var: f"max_{var}" for var in max_radiometer_data.data_vars})
        
        # Compute min along the 'range' dimension
        min_radiometer_data = radiometer_data.min(dim='range', skipna=True)
        min_radiometer_data = min_radiometer_data.rename({
            var: f"min_{var}" for var in min_radiometer_data.data_vars})
        
        # merge all Radiometer data 
        radiometer_data = xr.merge([mean_radiometer_data, std_radiometer_data, max_radiometer_data, min_radiometer_data])

        # reindex the radiometer data to match the mesonet data 
        radiometer_data = radiometer_data.reindex(time_5M=mesonet_data.time_5M, method='nearest', fill_value=0) 

        # Concatenate data lazily
        data = xr.merge([mesonet_data, radiometer_data])

        # Replace NaN values with 0 
        data = data.fillna(0)

        return data
   
    def add_precip_rate(self, data):
        """
        Add precipitation rate in mm/hr to the dataset, computed over 5 min intervals.
        Handles daily rainfall reset at 12am to avoid invalid values.
        """
    
        prev_precip = data.precip_total.shift(time_5M=1)

        # Compute raw difference
        precip_diff = data.precip_total - prev_precip

        # Detect resets (end of the day)
        resets = precip_diff < 0

        # If a reset is detected, use current precip value instead
        corrected_precip = xr.where(resets, data.precip_total, precip_diff)

        # Ensure no negative values
        precip_rate = corrected_precip.clip(min=0)
        
        # Convert to mm/hr
        precip_rate = precip_rate * 12

        # if precip_rate is nan, set it to 0 (last few examples)
        precip_rate = xr.where(np.isnan(precip_rate), 0, precip_rate) 

        return data.assign(precip_rate=precip_rate)

    def add_time_features(self, data): 
        """
        Add time-based features (sin/cos encoding) to the dataset.
        """
        data = data.assign(
            sin_time_of_day=(np.sin(2 * np.pi * data.time_5M.dt.hour / 24)).chunk({'time_5M': 1000}),
            cos_time_of_day=(np.cos(2 * np.pi * data.time_5M.dt.hour / 24)).chunk({'time_5M': 1000}),
            sin_day_of_year=(np.sin(2 * np.pi * data.time_5M.dt.dayofyear / 365)).chunk({'time_5M': 1000}),
            cos_day_of_year=(np.cos(2 * np.pi * data.time_5M.dt.dayofyear / 365)).chunk({'time_5M': 1000}),
        )
        # Convert the dataset to a Dask array for lazy evaluation
        return data
    
    def build_tf_dataset(self, data):
        """
        Convert xarray data to a TensorFlow dataset.
        """

        # Make time the first dimension 
        data_array = data.transpose('time_5M', 'stationID')

        # Randomly mask one station per example
        num_examples, num_stations, _ = data_array.shape
        random_station_indices = np.random.randint(0, num_stations, size=num_examples)

        # Extract target variable (precipitation rate)
        y = data_array[np.arange(num_examples), random_station_indices, -1]
        y = np.maximum(y, 0)  # Ensure no negative precipitation rates

        # Mask the selected station in the input data
        data_array[np.arange(num_examples), random_station_indices, :-1] = np.nan
        data_array = np.nan_to_num(data_array)

        # Prepare decoder inputs (latitude and longitude of the masked station)
        decoder_inputs = data_array[np.arange(num_examples), random_station_indices, :2]
        decoder_inputs = np.expand_dims(decoder_inputs, axis=1)

        # Prepare TensorFlow dataset
        inputs = {
            'encoder_inputs': data_array[:, :, :-1],
            'decoder_inputs': decoder_inputs,
        }
        labels = y
        tf_dataset = tf.data.Dataset.from_tensor_slices((inputs, labels))

        return tf_dataset

    def build_tf_dataset_dask(self, data):
        """
        Convert xarray data to a TensorFlow dataset using Dask for lazy evaluation.
        """
        var_names = list(data.data_vars.keys())
        precip_rate_index = var_names.index('precip_rate')

        # drop the columns that are not needed for training

        data_array = data.to_array().transpose('time_5M', 'stationID', 'variable') 
        dask_array = data_array.data.compute()

        num_examples, num_stations, num_features = dask_array.shape

        print("Examples, Stations, Features:") 
        print(num_examples, num_stations, num_features)
        
        def generator():
            for i in range(num_examples):
                print(f'Example {i+1}/{num_examples}') 
                
                # loading the data 
                example = dask_array[i]
                
                print("Computed example")
                # Randomly mask one station
                random_index = np.random.randint(0, num_stations)
                y = example[random_index, precip_rate_index]
                decoder_inputs = example[random_index, :2] 

                # Drop precip_rate from the example 
                example = np.delete(example, precip_rate_index, axis=1)

                # Mask the selected station 
                example[random_index] = np.nan

                example = np.nan_to_num(example) 

                decoder_inputs = np.expand_dims(decoder_inputs, axis=0)
                yield {
                    'encoder_inputs': example,
                    'decoder_inputs': decoder_inputs
                }, y


        
        output_signature = (
            {
                'encoder_inputs': tf.TensorSpec(shape=(num_stations, num_features -1), dtype=tf.float32),
                'decoder_inputs': tf.TensorSpec(shape=(1, 2), dtype=tf.float32)
            },
            tf.TensorSpec(shape=(), dtype=tf.float32)
        )

        tf_dataset = tf.data.Dataset.from_generator(generator, output_signature=output_signature) 
    
        return tf_dataset

    def load_dataset(self):
        """
        Load and preprocess the dataset for all stations.
        """
        station_data = [self.load_station_data(station) for station in self.station_list]
        combined_data = xr.concat(station_data, dim='stationID')

        # # Add precipitation rate
        # combined_data = self.add_precip_rate(combined_data)

        # convert the var datatype to float32 or str for chunking and dask compatability
        # for var in combined_data.data_vars:
        #     if combined_data[var].dtype == 'O': # object type
        #         try:
        #             combined_data[var] = combined_data[var].astype('float32')
        #         except:
        #             combined_data[var] = combined_data[var].astype('str')            

        print('combined data, Now moving to build tf dataset')
        
        # build tf_dataset
        tf_dataset = self.build_tf_dataset_dask(combined_data) 

        # Save the dataset if specified
        if self.save_dataset:
            if not os.path.exists(self.save_path):
                os.makedirs(self.save_path)
            save_path = os.path.join(self.save_path, 'tf_dataset', str(self.experiment_number))
            tf_dataset.save(save_path)
            print(f"Dataset saved to {save_path}")

        return tf_dataset 
