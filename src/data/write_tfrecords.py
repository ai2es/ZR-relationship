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

from turtle import down
import tensorflow as tf
import os
import numpy as np
import glob
from datetime import datetime
import download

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



if __name__ == "__main__":
    
    args = download.create_parser().parse_args()
    print(args)
    
    # Get the radar files and the precip files
    precip_files = download.get_precip_files(args)
    
    print(type(precip_files))
    precip_data = download.getMesonetData(precip_files[0])
    
       
    # args = download.create_parser().parse_args()
    # Get the radar files and the precip files
    # precip_files = download.get_precip_files(args)
