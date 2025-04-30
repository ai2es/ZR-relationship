"""
In this program we will process the data files and write them to tfrecords. 
TF Records are a binary format for storing data.

We will be using protobufs in this program.
Protocol buffers are a cross-platform, cross-language library for efficient serialization of structured data.

Reference:
https://www.tensorflow.org/tutorials/load_data/tfrecord


Note: In general, you should shard your data across multiple files so that you can parallelize I/O (within a single host or across multiple hosts). 
The rule of thumb is to have at least 10 times as many files as there will be hosts reading data. 
At the same time, each file should be large enough (at least 10 MB+ and ideally 100 MB+) so that you can benefit from I/O prefetching. 
For example, say you have X GB of data and you plan to train on up to N hosts. 
Ideally, you should shard the data to ~10*N files, as long as ~X/(10*N) is 10 MB+ (and ideally 100 MB+). 
If it is less than that, you might need to create fewer shards to trade off parallelism benefits and I/O prefetching benefits.

Note 2: While useful, these structures are optional. 
There is no need to convert existing code to use TFRecords, unless you are using tf.data and reading data is still the bottleneck to training. 
You can refer to Better performance with the tf.data API for dataset performance tips.
"""

from gettext import find
from requests import get
import tensorflow as tf
import numpy as np
from datetime import datetime
import src.data.legacy.download as download
from parser import create_parser
import sys
sys.path.append('./')
 
# Fundamentally, a tf.train.Example is a {"string": tf.train.Feature} mapping.
# The tf.train.Feature message type can accept one of the following three types (See the .proto file for reference).

def _bytes_feature(value):
  """Returns a bytes_list from a string / byte."""
  if isinstance(value, type(tf.constant(0))):
    value = value.numpy() # BytesList won't unpack a string from an EagerTensor.
  return tf.train.Feature(bytes_list=tf.train.BytesList(value=[value]))

def _float_feature(value):
  """Returns a float_list from a float / double."""
  return tf.train.Feature(float_list=tf.train.FloatList(value=[value]))

def _int64_feature(value):
  """Returns an int64_list from a bool / enum / int / uint."""
  return tf.train.Feature(int64_list=tf.train.Int64List(value=[value]))

"""
 https://www.tensorflow.org/api_docs/python/tf/io/serialize_tensor

tf.io.parse_tensor: inverse operation of tf.io.serialize_tensor that 
transforms a scalar string containing a serialized Tensor in little-endian format 
into a Tensor of a specified type.

.SerializeToString, serializes a proto to a binary-string
.ParseFromString, parses a binary-string to fill a proto
"""

def find_nearest_index(array, value):
    array = np.asarray(array)
    idx = (np.abs(array - value)).argmin()
    return idx

def getTimeString(t):
    return datetime.utcfromtimestamp(t).strftime('%Y%m%d_%H%M%S')

def execute_exp(args):
    # Get the radar files and the precip files
    precip_files = download.get_precip_files(args)
    # print(type(precip_files))
    mesonet_data = download.getMesonetData(precip_files[0])
    
    # Get the station index from the mesonet data
    station_index = np.where(mesonet_data['station'][:] == args.mesonet_location)[0] 
    # np.where creates a tuple of arrays. We want the first element of the tuple as the station name is unique.

    station_lon = mesonet_data['lon'][station_index].data
    station_lat = mesonet_data['lat'][station_index].data
    print(station_lon, station_lat)

    # Get the radar location
    if args.location == None:
        args.location = download.getClosestRadarLocation(args, lat = station_lat, lon = station_lon)
    
    # Get the radar files from the location and day
    radar_files = download.return_filenames(args)

    #Get the radar record times and find the nearest time to the Mesonet station time
    radar_times = [int(file.split('_')[-2]) for file in radar_files]
    #Get the time from the station
    ts = mesonet_data['time_5M'][:].data

    #for t in ts:
        # Get the time from the timestamp
    hms = download.getHMS(ts[0])
    hms = find_nearest_index(radar_times, hms)

    st = getTimeString(ts[0])
    radarFilename = radar_files[hms]
    radar = download.getRadarData(radarFilename)

    print('Radar Data Loaded successfully from file: ', radarFilename)


    """
    Get Precipitation data for the mesonet location as an array of 5M precipitation values with respect to time.

    Precipitation data is stored in the mesonet_data['precip_5M'] array. and we will only get the one for the station_index
    """

    precip_data = mesonet_data['precip'][station_index,:][0].data
    print(precip_data)

    reflectivity_data = radar.fields['reflectivity']['data']
    # print(radar.fields.keys())
    # # print(ts)
    #print(datetime.utcfromtimestamp(ts[0]).strftime('%Y%m%d_%H%M%S'))


    # args = download.create_parser().parse_args()
    # Get the radar files and the precip files
    # precip_files = download.get_precip_files(args)
    return None

if __name__ == "__main__":
    
    args = create_parser().parse_args()
    print(args)

    execute_exp(args)
    
    
