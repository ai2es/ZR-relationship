
import numpy as np 
import tensorflow as tf 
from keras.layers import Layer 
from keras import ops 
import keras 


class LatLonEmbedding(keras.layers.Layer):
    '''
    This is V4 of the LatLonEmbedding class. 

    UPDATE: It changes the dimensionality of the embedding based on the input data shape and the provided d_model. 

    This class represents encoding of lat and lon from the inputs and the return would be embedding and the data going 
    to the shape that is close to 2^n for simplified model training. 

    On a second thought, We might just take the input from the user and work on the dimensionality problem inside the class. 

    First and foremost thing is to identify the lat and lon form the input. Then we can go about rest of the data.

    The input shape is (batch_size, seq_length, 2 + x) where 2 is the lat and lon. and x is rest of the data. 
    seq_length represents the different stations and batch_size is the number of samples. 

    The output shape is (batch_size, seq_length, d_model) where d_model is the embedding size or intermediate dimensionality for the model.

    '''
    def __init__(self, d_model, max_lat, max_lon, min_lat, min_lon, **kwargs):
        '''
        Initialize the LatLonEmbedding layer.
        Args:
            d_model: The dimensionality of the embedding space.
        
            max_lat: The maximum latitude value.
            max_lon: The maximum longitude value.
            min_lat: The minimum latitude value.
            min_lon: The minimum longitude value.

            I am not sure of what to use the kwargs for? but it might have a use case in the future 
        
        '''
        super(LatLonEmbedding, self).__init__(**kwargs)
        self.d_model = d_model
        self.max_lat = max_lat
        self.max_lon = max_lon
        self.min_lat = min_lat
        self.min_lon = min_lon
    
    def positional_encoding(self, position, dimensionality):
        '''
        This function is used to create the positional encoding for the input data. 
        The positional encoding is used to give the model a sense of the position of the data in the sequence. 
        The positional encoding is added to the embedding to give the model a sense of the position of the data in the sequence. 

        Args:
            position: The position of the data in the sequence.
            dimensionality: The dimensionality of the embedding space.

        Returns:
            A tensor of shape (1, position, dimensionality) representing the positional encoding.
        '''
        epsilon = 1e-6   
        # create n frequencies for the positional encoding 
        w = 1/(np.arange(dimensionality//2, dtype=np.float32) + epsilon)
        encodings = position * w 
        # apply sin 
        sines = np.sin(encodings) 
        # apply cos
        cosines = np.cos(encodings) 
        pos_encoding = np.concatenate([sines, cosines], axis=-1) 
        # print('Postional encoding shape: ',pos_encoding.shape) 
        # pos_encoding = np.expand_dims(pos_encoding, axis=0) 
        return tf.cast(pos_encoding, dtype=tf.float32) 

    
    def call(self, inputs):
        '''
        The call method is used to define forward pass of the layer.
        We will process the whole input and then return the embedding of the lat and lon in the call function. 

        '''
        # Extract lat and lon from the inputs
        # considering they are tensors, we will use tensorflow specific toolkit? 
        # we can test with tensorflow.numpy and see if it works. 
        batch_size, seq_length, data_shape = keras.ops.shape(inputs) 

        # Extract lat and lon from the inputs 
        lat = inputs[:, :, 0] 
        lon = inputs[:, :, 1] 

        # Normalize lat and lon 
        lat = (lat - self.min_lat) / (self.max_lat - self.min_lat) 
        lon = (lon - self.min_lon) / (self.max_lon - self.min_lon) 

        # Expand the lat and lon to match the shape of the inputs    
        lat = tf.expand_dims(lat, axis=-1) 
        lon = tf.expand_dims(lon, axis=-1) 

        # calculate the dimensionality of the model.
        dimensionality = self.d_model - data_shape

        # Check if the dimensionality is valid and bring it to be a multiple of 4 
        padder = dimensionality % 4
        dimensionality = dimensionality - padder

        # If not we will pad rest of the dimensions 
        if padder > 0:
            inputs = tf.pad(inputs, [[0, 0], [0, 0], [0, padder]], constant_values=0)

        # Check if the dimensionality is less than 2
        if dimensionality < 2:
            raise ValueError('Not enough dimensions to add embedding to. Please provide greater number for the d_model parameter.')
        # Create the positional encoding 
        lat_pos_encoding = self.positional_encoding(lat, dimensionality//2)
        lon_pos_encoding = self.positional_encoding(lon, dimensionality//2)  
        # Concatenate lat and lon pos encoding with the data 

        print(lat_pos_encoding.shape, lon_pos_encoding.shape) 

        concat_inputs = tf.concat([lat_pos_encoding, lon_pos_encoding, inputs], axis=-1)
        
        # Output will be of shape (batch_size, seq_length, d_model) 
        return concat_inputs
    
    def compute_output_shape(self, input_shape):
        # The output shape is same as the input shape with the last dimension 
        # changed to d_model
        return (input_shape[0], input_shape[1], self.d_model)
    
    def get_config(self):
        config = super().get_config()
        config.update({
            'd_model': self.d_model,
            'max_lat': self.max_lat,
            'max_lon': self.max_lon,
            'min_lat': self.min_lat,
            'min_lon': self.min_lon
        })
        return config