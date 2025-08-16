import xarray as xr
import numpy as np
import tensorflow as tf
import pandas as pd
import glob
import sys, os
import argparse 
from tqdm import tqdm
import time

sys.path.append('/ourdisk/hpc/ai2es/vishnupk/ZR-relationship/src/attention/')

def create_args(): 
    parser = argparse.ArgumentParser(description="Create radar dataset for Mesoformer")
    parser.add_argument('--year', type=str, default='2021', help='Year of the dataset')
    parser.add_argument('--month', type=str, default='01', help='Month of the dataset') 
    return parser.parse_args()

# -------------------- Config --------------------
args = create_args()
if len(args.month) == 1:
    args.month = '0' + args.month
RADAR_PATH = f'/home/vishnupk/ai2es/vishnupk/MRMS/processed/{args.year}/{args.year}{args.month}*'
MESO_PATH = f'/home/vishnupk/ai2es/vishnupk/mesonet/combined/{args.year}/{args.year}{args.month}_combined.nc'
STATIONS = ['VOOR', 'DUAN', 'MEDU', 'SCHO', 'KIND', 'BRON', 'CROG', 'WANT', 'SOUT', 'DOVE', 'SPRA', 'STEP', 'COBL']
TEST_STATIONS = ['SPRA', 'STEP', 'COBL']
TRAIN_STATIONS = ['VOOR', 'DUAN', 'MEDU', 'SCHO', 'KIND', 'BRON', 'CROG', 'WANT', 'SOUT', 'DOVE']
TFDATASET_PATH = f'/home/vishnupk/ai2es/vishnupk/mesoformer/radar/three_stations/{args.year}/rdr{args.year}{args.month}_tfdataset'
TXT_FILE = f'/home/vishnupk/ai2es/vishnupk/mesoformer/radar/three_stations/{args.year}/rdr{args.year}{args.month}.txt'
# -------------------- Data Loading --------------------
def load_radar_data(path):
    files = sorted(glob.glob(path))
    print(f"Radar files: {files}")
    return xr.open_mfdataset(files, engine='netcdf4', combine='by_coords', chunks='auto')

def load_meso_data(path):
    return xr.open_mfdataset(path)

# -------------------- Time Matching --------------------
def match_times(rds, meso_data, max_diff_minutes=4):
    rad_time = np.array([np.datetime64(t) for t in rds.time.values])
    meso_time = np.array([np.datetime64(t) for t in meso_data.time.values])
    time_diff = rad_time - meso_time[:, None]
    indices = np.where(np.abs(time_diff) < np.timedelta64(max_diff_minutes, 'm'))
    return indices, rad_time, meso_time

def filter_by_time(ds, indices, axis=1):
    return ds.isel(time=np.unique(indices[axis]))

# -------------------- Data Preparation --------------------
def prepare_meso_data(meso_data, indices, stations):
    filtered = meso_data.isel(time=np.unique(indices[1]))
    filtered = filtered.sel(station=stations)
    filtered = filtered.fillna(0)
    filtered = filtered.sel(range=slice(0, 10000))
    return filtered

def split_stations(data, train_stations, test_stations):
    encoder = data.sel(station=train_stations)
    decoder = data.sel(station=test_stations)
    return encoder, decoder

def separate_vars(encoder_stations):
    var_names = list(encoder_stations.data_vars)
    with_range, without_range = [], []
    for var in var_names:
        if 'range' in encoder_stations[var].dims:
            with_range.append(var)
        else:
            without_range.append(var)
    without_range.remove('precip_rate')
    return with_range, without_range

def build_arrays(encoder_stations, decoder_stations, with_range, without_range):
    en_range_data = encoder_stations[with_range].to_array().transpose('time', 'station', 'range', 'variable')
    en_no_range_data = encoder_stations[without_range].to_array().transpose('time', 'station', 'variable')
    de_input = decoder_stations[['lat', 'lon']].to_array().transpose('time', 'station', 'variable')
    output = decoder_stations['precip_rate'].transpose('time', 'station')
    return en_range_data, en_no_range_data, de_input, output

def get_radar_array(rds):
    return rds.to_dataarray().transpose('time', 'latitude', 'longitude', 'variable')

# -------------------- Generator --------------------
def make_generator(en_range_data, en_no_range_data, de_input, output, radar, test_stations):
    def generator():
        for i in range(len(en_range_data)):
            en_range = en_range_data[i]
            en_no_range = en_no_range_data[i]
            rdr = radar[i]
            station = np.random.randint(len(test_stations))
            # de_input_data = de_input[i][station].expand_dims('station', axis=0)
            de_input_data = de_input[i]
            output_data = output[i][station]
            class_ = 0 if output_data < 0.2 else 1
            yield {
                'encoder_range': en_range,
                'encoder_no_range': en_no_range,
                'decoder_input': de_input_data,
                'radar_input': rdr,
            }, (output_data, class_), 
    return generator

def get_output_signature(en_range_shape, en_no_range_shape, de_input_shape, radar_shape):
    return ({
        'encoder_range': tf.TensorSpec(shape=en_range_shape, dtype=tf.float32),
        'encoder_no_range': tf.TensorSpec(shape=en_no_range_shape, dtype=tf.float32),
        'decoder_input': tf.TensorSpec(shape=de_input_shape, dtype=tf.float32),
        'radar_input': tf.TensorSpec(shape=radar_shape, dtype=tf.float32),
    }, (tf.TensorSpec(shape=(), dtype=tf.float32),
       tf.TensorSpec(shape=(), dtype=tf.int32)))


# -------------------- Processing Function --------------------
def process_fn(inputs, labels):
    # Check for NaN and Inf values in inputs and remove them


    return inputs, labels



# -------------------- Main --------------------
def main():
    print("Creating radar dataset...")
    print(f"Year: {args.year}, Month: {args.month}") 
    
    # Check if the outputfile already exists 
    if os.path.exists(TFDATASET_PATH):
        print(f"Dataset already exists at {TFDATASET_PATH}. Skipping creation.")
        return

    rds = load_radar_data(RADAR_PATH)
    meso_data = load_meso_data(MESO_PATH)
    indices, rad_time, meso_time = match_times(rds, meso_data)
    filtered_radar_ds = filter_by_time(rds, indices, axis=1)
    filtered_meso_ds = prepare_meso_data(meso_data, indices, STATIONS)
    encoder_stations, decoder_stations = split_stations(filtered_meso_ds, TRAIN_STATIONS, TEST_STATIONS)
    with_range, without_range = separate_vars(encoder_stations)
    en_range_data, en_no_range_data, de_input, output = build_arrays(encoder_stations, decoder_stations, with_range, without_range)
    radar = get_radar_array(filtered_radar_ds)

    # print(f"Shape of encoder data with range: {en_range_data.shape}")
    # print(f"Shape of encoder data without range: {en_no_range_data.shape}")
    # print(f"Shape of decoder data: {de_input.shape}")
    # print(f"Shape of output data: {output.shape}")
    # print(f"Shape of radar data: {radar.shape}") 

    generator = make_generator(en_range_data, en_no_range_data, de_input, output, radar, TEST_STATIONS)
    output_signature = get_output_signature(
        en_range_data.shape[1:], en_no_range_data.shape[1:], de_input.shape[1:], radar.shape[1:]
    )

    dataset = tf.data.Dataset.from_generator(generator, output_signature=output_signature)

    # Parallel map and prefetch
    dataset = dataset.map(process_fn, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    # # Show progress and timing
    # count = 0
    # total_time = 0
    # start_time = time.time()
    # for inputs, labels in tqdm(dataset):
        
    #     end_time = time.time()
    #     count += 1
    #     total_time += (end_time - start_time)
    #     if count % 100 == 0:
    #         print(f"Processed {count} batches...")
        
    #     print(f"Batch {count} took {end_time - start_time:.4f} seconds")
    #     start_time = time.time()
    # print(f"Total batches: {count}")
    # print(f"Average time per batch: {total_time / max(count,1):.4f} seconds")

    print(f"Dataset saving to {TFDATASET_PATH}")
    dataset.save(TFDATASET_PATH)

    # save an empty txt file to indicate the dataset is created 
    with open(TXT_FILE, 'w') as f:
        f.write(f"Radar dataset for {args.year}-{args.month} created successfully.\n")
        f.write(f"Total number of samples: {len(en_range_data)}\n")
        f.write(f"Encoder stations: {TRAIN_STATIONS}\n")
        f.write(f"Decoder stations: {TEST_STATIONS}\n") 
    print(f"Dataset metadata saved to {TXT_FILE}")
    

    # print(f"Dataset saved to {TFDATASET_PATH}")

if __name__ == "__main__":
    main()
