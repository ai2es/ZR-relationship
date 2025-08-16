# Check if the model support functions are working correctly 

# Make sure the file is importable, if not, adjust the path os.getcwd() to check the current directory 
# and add the src/attention path to sys.path if needed 

from model_support import *
import os 
import numpy as np 
import argparse 
from keras.utils import plot_model
import tensorflow as tf

def check_positional_encoding_shapes(): 
    print("Testing positional encoding function...")
    # Create a dummy input tensor with lat and lon values (batch_size, stations, 2)
    batch_size = 32
    stations = 10
    
    dummy_tensor = tf.random.uniform((batch_size, stations, 2), minval=-90, maxval=90, dtype=tf.float32)

    # dummy_input = np.array([[40.7128, -74.0060], [34.0522, -118.2437]], dtype=np.float32) # shape (2, 2)
    # dummy_tensor = tf.convert_to_tensor(dummy_input)
    print("Dummy tensor shape: ", dummy_tensor.shape) # Expected shape (32,10,2)
    embed_layer = EmbedLatLon(embed_dim=64) 

    # Complete positional encoding by concatenating lat and lon encodings 
    poss_encoding_full = embed_layer(dummy_tensor)
    print("Full Positional Encoding shape: ", poss_encoding_full.shape) # Expected shape (2, 64)

    assert poss_encoding_full.shape == (batch_size, stations, 64), "Full positional encoding shape is incorrect"
    print("Positional encoding function test passed!")

def check_patches_shapes(): 
    print("Testing patch extraction function...")
    # Create a dummy input tensor with shape (batch_size, height, width, channels)
    batch_size = 4
    height = 2048
    width = 2048
    channels = 1
    dummy_tensor = tf.random.uniform((batch_size, height, width, channels), dtype=tf.float32)

    print("Dummy tensor shape: ", dummy_tensor.shape) # Expected shape (4,32,32,3)
    lat_input = tf.random.uniform((batch_size, 10, 1), minval=-77, maxval=-74, dtype=tf.float32)
    lon_input = tf.random.uniform((batch_size, 10, 1), minval=42, maxval=44, dtype=tf.float32) 
    lat_lon_input = tf.concat([lat_input, lon_input], axis=-1) # shape (4,10,2)

    print("Lat/Lon tensor shape: ", lat_lon_input.shape) # Expected shape (4,10,2)
    # Define patch size and stride
    patch_size = (32,32)
    stride = 1
    # Extract patches using the function
    patchify = ExtractPatch(patch_size=patch_size)
    patches = patchify(dummy_tensor, lat_lon_input)
    print("Extracted patches shape: ", patches.shape) # Expected shape (batch_size, num_patches, patch_size*patch_size*channels)

    # Calculate expected number of patches
    stations = lat_lon_input.shape[1]  # Number of stations

    assert patches.shape == (batch_size, stations, patch_size[0] , patch_size[1] , channels), "Extracted patches shape is incorrect"
    print("Patch extraction function test passed!")

def create_args():
    """
    Function to return the  args for the model.
    """ 
    args = argparse.Namespace(
        d_model = 256,
        num_layers = 2,
        num_heads = 8,   
        patch_size_lat = 16,  # Number of latitude points in each patch
        patch_size_lon = 16,  # Number of longitude points in each patch
        start_lat = 40.47658,
        start_lon = -79.76259,  
        lat_spacing = 0.01,
        lon_spacing = 0.01,
        dff = 512,  # Dimension of the feed-forward network 
        embed_dim = 64,
        num_radiometer_layers = 7,  # Number of radiometer layers 
        # Expand before Max-Pooling 
        radiometer_filters = [8, 8, 16, 16, 32, 64, 128],  # Number of filters in the radiometer layers
        num_radar_layers = 5,  # Number of radar layers
        radar_filters = [8, 16,32,64,128],  # Number of filters in the radar layers
        num_dense_layers = 2,  # Number of dense layers 
        dense_units = [128, 64],  # Number of units in the dense layers
    ) 

    return args

def create_model():


    print("Creating a dummy model for testing...")
    # Create a simple model with a few layers
    args = create_args() 

    # Load the sample dataset

    sample_inputs = tf.data.Dataset.load('/home/vishnupk/ai2es/vishnupk/mesoformer/radar/2022/rdr202201_tfdataset')  # Load the sample dataset
    sample_inputs = sample_inputs.batch(4).take(10) # Batch the dataset to create a sample input 

    model = Mesoformer(args)

    # Build the model with the sample inputs 
    sample_batch = next(iter(sample_inputs))
    inputs = sample_batch[0]  # Unpack the first element (the dict of inputs)
    model(inputs)

    print("Model created with inputs")  # Print the input shape to verify 
    # model.predict(sample_inputs, steps = 10)  # Call the model to ensure it builds correctly


    # Compile the model
    model.compile(optimizer='adam', loss=['mse','binary_crossentropy'], metrics=['mae', 'binary_accuracy'])  # Compile the model with a simple loss and metrics
    print("Model compiled successfully!") 

    # model.summary(expand_nested = True)  # Print the model summary to verify its structure
    # Fit the model to ensure it can process the inputs 
    model.fit(sample_inputs, epochs=5, steps_per_epoch=2)  # Fit the model to ensure it can process the inputs
    # Check if the model can process the sample inputs
    model.predict(sample_inputs, steps=10)  # Predict with the sample inputs to ensure it works

    # output = model(sample_inputs) 
    # output = model(sample)

    return model

if __name__ == "__main__": 
    print("Testing model support functions...")
    

    # check_positional_encoding_shapes() 
    # check_patches_shapes()
    model = create_model() 

    print(model.summary()) # Print the model summary to verify its structure
    print("Model created successfully!")

    plot_model(model, to_file='mesoformer.png', show_shapes=True, show_layer_names=True, expand_nested = True )  # Save the model plot 
    print("All tests passed!") 