# from src.attention.transformer import Transformer
import tensorflow as tf 
import numpy as np 
import keras
import os
os.environ['KERAS_BACKEND'] = 'tensorflow'
from keras.layers import Layer 
from keras_hub.layers import TransformerEncoder, TransformerDecoder



# I am developing a transformer model with a CNN heads and a dense tail. 
# This file will try to encompass all the files needed for the model.
# Custom keras layers and functions have to be serializable to save and load the model. 
# So we will use the @keras.saving.register_keras_serializable() decorator to register these custom layers. 


@keras.saving.register_keras_serializable()
class EmbedLatLon(Layer):
    # The objective of this layer is to embed the latitude and longitude into a higher dimensional space.
    # We also have a notion of normalization here. so the start and end lat lon can be normalized to 0-1 range.
    # We will set the default embedding to 64 dimensions. (32 Lat and 32 Lon each)
    # Spatially we will restrict the lat lon to be within the NY state. 
    def __init__(self, embed_dim=64, max_lat=45.0153, max_lon=-71.7517, min_lat=40.4772, min_lon=-79.7624, **kwargs):
        '''
        
        Initialize the EmbedLatLon layer.

        Args:
            embed_dim: The dimensionality of the embedding space. Default is 64.
            max_lat: The maximum latitude value. Default is 45.0153 (Northernmost point in NY).
            max_lon: The maximum longitude value. Default is -71.7517 (Easternmost point in NY).
            min_lat: The minimum latitude value. Default is 40.4772 (Southernmost point in NY).
            min_lon: The minimum longitude value. Default is -79.7624 (Westernmost point in NY).
            kwargs: Additional keyword arguments for the Layer class.

        '''

        super(EmbedLatLon, self).__init__(**kwargs)
        self.embed_dim = embed_dim // 2 # Half for lat and half for lon
        self.max_lat = max_lat
        self.max_lon = max_lon
        self.min_lat = min_lat
        self.min_lon = min_lon

    def positional_encoding(self, position, dimensionality):
        
        epsilon = 1e-6
        w = 1/(keras.ops.cast(keras.ops.arange(dimensionality//2, dtype=tf.float32), tf.float32) + epsilon)
        # dimensionality is self.embed_dim, let's assume 32. So dimensionality//2 is 16.
        # w shape: (16,)

        encodings = keras.ops.expand_dims(position, axis=-1) * keras.ops.expand_dims(w, axis=0)
        # tf.expand_dims(position, axis=-1) -> (None, 10, 1, 1)
        # tf.expand_dims(w, axis=0) -> (1, 16)
        # Multiplication (broadcasting): (None, 10, 1, 16)
        # UPDATE: With keras ops, the multiplication will be handled correctly. with shape (None, 10, 16)


        sines = keras.ops.sin(encodings)
        cosines = keras.ops.cos(encodings)
        
        pos_encoding = keras.ops.concatenate([sines, cosines], axis=-1)
        # sines and cosines will be (None, 10, 16)
        # concat_inputs will be (None, 10, 32)
     
        return keras.ops.cast(pos_encoding, dtype=tf.float32)

    def positional_encoding_old(self, position, dimensionality):
        '''
        This function is used to create the positional encoding for the input data. 
        The positional encoding is used to give the model a sense of the position of the station in Lat lon space. 

        Args:
            position: The position of the data in the lat lon space.
            dimensionality: The dimensionality of the embedding space.

        Returns:
            A tensor of shape (1, position, dimensionality) representing the positional encoding.
        '''
    
        epsilon = 1e-6   
        # create n frequencies for the positional encoding 
        w = 1/(tf.cast(tf.range(dimensionality//2, dtype=tf.float32), tf.float32) + epsilon)

        encodings = tf.expand_dims(position, axis=-1) * tf.expand_dims(w, axis=0)
        
        # print('Encodings shape before squeeze: ', encodings.shape)
        # remove the extra dimension that we created for the multiplication 
        encodings = tf.squeeze(encodings) 

        # print the shape of encodings
        # print('Encodings shape: ', encodings.shape)
        # scale encodings by 1000 
        encodings = encodings * 1000 

        # apply sin 
        sines = tf.math.sin(encodings) 
        # apply cos
        cosines = tf.math.cos(encodings) 
        pos_encoding = tf.concat([sines, cosines], axis=-1) 
        # print('Postional encoding shape: ',pos_encoding.shape) 
        # pos_encoding = tf.expand_dims(pos_encoding, axis=0) 
        return tf.cast(pos_encoding, dtype=tf.float32) 


    def build(self, input_shape): 
        '''
        The build method is used to create the weights of the layer. 
        We will not create any weights in this layer. 
        '''
        # We are not creating any weights in this layer. 
        pass

    def compute_output_shape(self, input_shape):
        '''
        Compute the output shape of the layer.

        Args:
            input_shape: The shape of the input tensor.

        Returns:
            The shape of the output tensor.
        '''

        output_shp = (input_shape[0], input_shape[1], self.embed_dim * 2)

        return output_shp

        # return (input_shape[0], input_shape[1], self.embed_dim * 2)

    def call(self, inputs):
        '''
        Call the EmbedLatLon layer.

        Args:
            inputs: A tensor of shape (batch_size, stations, meso_features) where the last dimension contains lat & lon.

        Returns:
            A tensor of shape (batch_size, stations, embed_dim) representing the embedded lat and lon.

        '''
        # Split the inputs into lat and lon
        lats = keras.ops.take(inputs, indices=0, axis=-1)
        lons = keras.ops.take(inputs, indices=1, axis=-1)

        # Normalize the lat and lon to 0-1 range 
        norm_lats = (lats - self.min_lat) / (self.max_lat - self.min_lat) 
        norm_lons = (lons - self.min_lon) / (self.max_lon - self.min_lon) 

        # Scaling is happening inside the positional encoding function now. 
        lat_positions = self.positional_encoding(norm_lats, self.embed_dim) 
        lon_positions = self.positional_encoding(norm_lons, self.embed_dim) 

        # Concatenate the lat and lon embeddings 
        concat_inputs = tf.concat([lat_positions, lon_positions], axis=-1)

        return concat_inputs

@keras.saving.register_keras_serializable()
class ExtractPatch(Layer):
    def __init__(self, patch_size=(32, 32), start_lat = 45.015 , start_lon = -79.755, spacing = 0.01, decoder = False, **kwargs):
        '''
        This layer extracts a patch from the radar data based on the latitude and longitude inputs.
        Args:
            patch_size: The size of the patch to be extracted. Default is (256, 256).
            start_lat: The starting latitude of the radar data. Default is 40.485 (Southernmost point in NY).
            start_lon: The starting longitude of the radar data. Default is -79.755 (Westernmost point in NY).
            spacing: The spacing between the radar data points. Default is 0.01 (approx 1km).
            kwargs: Additional keyword arguments for the Layer class.
        '''

        super(ExtractPatch, self).__init__(**kwargs)
        self.patch_size = patch_size
        self.start_lat = start_lat
        self.start_lon = start_lon
        self.latspacing = -spacing
        self.lonspacing = spacing
        if decoder: 
            self.stations = 1
        else:
            self.stations = 10  # This will be set in the build method based on the input shape 


    def build(self, input_shape):
        '''
        The build method is used to create the weights of the layer. 
        We will not create any weights in this layer. 
        '''

        self.input_shape = input_shape
        # self.stations = input_shape[1]  # Get the number of stations from the input shape

        super(ExtractPatch, self).build(input_shape)  # Call the parent class build method 
        

    def compute_output_shape(self, input_shape):
        '''
        Compute the output shape of the layer.

        Args:
            input_shape: The shape of the input tensor.

        Returns:
            The shape of the output tensor.
        '''
        # Assumes data to be (batch_size, stations, patches)
        return (input_shape[0], self.stations, self.patch_size[0], self.patch_size[1], 1)


    def call(self, inputs, lat_lon_inputs):
        '''
        Call the extract_patch layer.

        Args:
            inputs: A tensor of shape (batch_size, height, width, channels) representing the radar data.
            lat_lon_inputs: A tensor of shape (batch_size, stations, 2) where the last dimension contains [lat, lon].

        Returns:
            A tensor of shape (batch_size, stations, patch_size[0], patch_size[1], channels) representing the extracted patches.

        '''
        radar_data = inputs 
        batch_size = radar_data.shape[0]  # Get the batch size from the radar data shape
        self.stations = lat_lon_inputs.shape[1]  # Get the number of stations from the lat_lon inputs shape
        channels = radar_data.shape[-1]  # Get the number of channels from the radar data shape

        # Initialize an empty list to store the patches
        patches = []

        # Patch_size 
        patch_idx = self.patch_size[0]//2
        patch_idx = tf.cast(patch_idx, tf.int32) 

        # Updated to handle multiple batches at the same time, still need to loop over stations. 
        
        batch_patches = []
        for j in range(self.stations):
            lon = tf.gather(lat_lon_inputs[0, j, :], indices=[1], axis=-1)  # Get lat lon for the 1st batch only
            lat = tf.gather(lat_lon_inputs[0, j, :], indices=[0], axis=-1)

       

            # Calculate the pixel indices based on the lat lon and spacing
            lat_idx = tf.math.abs((lat - self.start_lat)//self.latspacing)
            lon_idx = tf.math.abs((lon - self.start_lon)//self.lonspacing)

            # print(f'Extracting patch for batch {i}, station {j} at lat {lat.numpy()}, lon {lon.numpy()} -> indices ({lat_idx.numpy()}, {lon_idx.numpy()})') 
            lat_idx = tf.cast(lat_idx, tf.int32)
            lon_idx = tf.cast(lon_idx, tf.int32)
            # Extract the patch

            patch = radar_data[:, lat_idx[0] - patch_idx: lat_idx[0] + patch_idx, lon_idx[0] - patch_idx: lon_idx[0] + patch_idx, :]


            print(f'Extracted patch shape for station {j}: {patch.shape}')
            batch_patches.append(patch)
        
        # Stack the patches to create a tensor of shape (batch_size, stations, patch_size[0], patch_size[1], channels)

        return tf.stack(batch_patches, axis=1)  # Stack along the station axis

@keras.saving.register_keras_serializable()
class ExtractPatchVectorized(Layer):
    def __init__(self, patch_size=(32, 32), start_lat=45.015, start_lon=-79.755, spacing=0.01, **kwargs):
        super(ExtractPatchVectorized, self).__init__(**kwargs)
        self.patch_size = patch_size
        self.start_lat = start_lat
        self.start_lon = start_lon
        self.latspacing = -spacing  # decreasing latitude (north to south)
        self.lonspacing = spacing   # increasing longitude (west to east)

    def call(self, radar_data, lat_lon_inputs):
        """
        Args:
            radar_data: Tensor of shape (B, H, W, C)
            lat_lon_inputs: Tensor of shape (B, S, 2) → [lat, lon]
        Returns:
            Tensor of shape (B, S, patch_h, patch_w, C)
        """
        B = tf.shape(radar_data)[0]  # Batch size (dynamic)
        H = tf.shape(radar_data)[1]  # Radar data height
        W = tf.shape(radar_data)[2]  # Radar data width
        C = tf.shape(radar_data)[3]  # Radar data channels (e.g., 1)
        S = tf.shape(lat_lon_inputs)[1] # Number of stations (e.g., 10 or 1)
        ph, pw = self.patch_size # Patch height, patch width (e.g., 32, 32)
        half_ph, half_pw = ph // 2, pw // 2

        # === Convert lat/lon to pixel indices ===
        # lats and lons will be (B, S)
        lats = lat_lon_inputs[..., 0]
        lons = lat_lon_inputs[..., 1]

        # Calculate pixel indices. Ensure correct sign for spacing.
        # If start_lat is max_lat (northernmost) and latspacing is negative (moving south),
        # then (lats - self.start_lat) will be negative or zero. Dividing by negative latspacing
        # will make it positive, representing distance from top.
        lat_idx = tf.cast((lats - self.start_lat) / self.latspacing, tf.int32)  # (B, S)
        lon_idx = tf.cast((lons - self.start_lon) / self.lonspacing, tf.int32)  # (B, S)

        # Clip to stay inside radar grid, considering patch boundaries
        # Ensure indices are within valid range for the *center* of the patch
        lat_idx = tf.clip_by_value(lat_idx, half_ph, H - half_ph - (ph % 2)) # Adjust for odd patch sizes
        lon_idx = tf.clip_by_value(lon_idx, half_pw, W - half_pw - (pw % 2)) # Adjust for odd patch sizes

        # === Create grid offsets for patch ===
        # These define the relative pixel positions within a patch
        dy = tf.range(-half_ph, ph - half_ph, dtype=tf.int32)  # (ph,) e.g., for 32x32, -16 to 15
        dx = tf.range(-half_pw, pw - half_pw, dtype=tf.int32)  # (pw,) e.g., for 32x32, -16 to 15
        dy_grid, dx_grid = tf.meshgrid(dy, dx, indexing='ij')  # (ph, pw)

        # Expand dims to match (B, S, ph, pw) for broadcasting
        dy_grid = tf.reshape(dy_grid, (1, 1, ph, pw))  # (1, 1, ph, pw)
        dx_grid = tf.reshape(dx_grid, (1, 1, ph, pw))  # (1, 1, ph, pw)

        # === Calculate absolute pixel coordinates for each point in each patch ===
        # lat_idx is (B, S), expand to (B, S, 1, 1) for broadcasting
        lat_grid = tf.expand_dims(tf.expand_dims(lat_idx, -1), -1) + dy_grid  # (B, S, ph, pw)
        lon_grid = tf.expand_dims(tf.expand_dims(lon_idx, -1), -1) + dx_grid  # (B, S, ph, pw)

        # Clip again to ensure indices are within the radar_data bounds (0 to H-1, 0 to W-1)
        lat_grid = tf.clip_by_value(lat_grid, 0, H - 1)
        lon_grid = tf.clip_by_value(lon_grid, 0, W - 1)

        # === Prepare indices for tf.gather_nd ===
        # We need indices of shape (B, S, ph, pw, 3) where the last dim is [batch_idx, lat_coord, lon_coord]
        b_idx = tf.reshape(tf.range(B), (B, 1, 1, 1, 1)) # (B, 1, 1, 1, 1)
        b_idx = tf.tile(b_idx, [1, S, ph, pw, 1])       # (B, S, ph, pw, 1)

        # Stack batch index, latitude grid, and longitude grid
        # lat_grid and lon_grid are (B, S, ph, pw)
        # Need to expand their last dim to 1 before stacking
        gather_idx = tf.stack([b_idx[..., 0], lat_grid, lon_grid], axis=-1)  # (B, S, ph, pw, 3)

        # === Gather the pixels ===
        # tf.gather_nd expects the first argument to be the tensor to gather from.
        # The indices specify the coordinates in that tensor.
        # radar_data is (B, H, W, C).
        # gather_idx is (B, S, ph, pw, 3) where the 3 corresponds to [batch_idx, row_idx, col_idx].
        # gather_nd will return (B, S, ph, pw, C).

        patches = tf.gather_nd(radar_data, gather_idx)  # (B, S, ph, pw, C)

        return patches

    def compute_output_shape(self, input_shape):
        # input_shape: ((B, H, W, C), (B, S, 2))
        radar_shape, latlon_shape = input_shape
        B = radar_shape[0]
        S = latlon_shape[1]
        C = radar_shape[3]
        return (B, S, self.patch_size[0], self.patch_size[1], C)

@keras.saving.register_keras_serializable()
class Encoder(keras.layers.Layer):
    """
    Transformer Encoder block. 
    """
    def __init__(self, num_heads, intermediate_dim, kernel_regularizer, Dropout_rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.mha = keras.layers.MultiHeadAttention(num_heads=num_heads, key_dim=intermediate_dim, kernel_regularizer=kernel_regularizer, name='encoder_mha')
        self.ffn = keras.Sequential([
            keras.layers.Dense(intermediate_dim, activation="elu", kernel_regularizer=kernel_regularizer, name='encoder_ffn_dense1'),
            keras.layers.Dense(intermediate_dim, kernel_regularizer=kernel_regularizer, name='encoder_ffn_dense2'),
        ], name='encoder_ffn')
        self.layernorm1 = keras.layers.LayerNormalization(epsilon=1e-6, name='encoder_ln1')
        self.layernorm2 = keras.layers.LayerNormalization(epsilon=1e-6, name='encoder_ln2')
        self.dropout1 = keras.layers.Dropout(Dropout_rate)
        self.dropout2 = keras.layers.Dropout(Dropout_rate)

    def call(self, inputs, training=False):
        attn_output = self.mha(query=inputs, value=inputs, key=inputs)
        attn_output = self.dropout1(attn_output, training=training)
        # Add & Norm
        proj_input = self.layernorm1(inputs + attn_output)

        # Feed-Forward Network 
        ffn_output = self.ffn(proj_input)
        ffn_output = self.dropout2(ffn_output, training=training)
        
        # Add & Norm
        return self.layernorm2(proj_input + ffn_output)
    
    def compute_output_shape(self, input_shape):
        """
        Computes the output shape of the TransformerEncoder.
        This method is crucial for Keras to build the model summary
        and infer shapes correctly when layers have multiple inputs.

        Args:
            input_shape: A tuple containing the shape of the input to the call method.
                         For TransformerEncoder, it will be (encoder_input_shape,).
        """
        # The output shape of the encoder typically matches the shape of its input sequence.
        return input_shape
    
@keras.saving.register_keras_serializable()
class Decoder(keras.layers.Layer):
    """
    Transformer Decoder block.
    """
    def __init__(self, num_heads, intermediate_dim, kernel_regularizer, Dropout_rate=0.1, **kwargs):
        super().__init__(**kwargs)
        # self.mha1 = keras.layers.MultiHeadAttention(num_heads=num_heads, key_dim=intermediate_dim, name='decoder_self_attn')
        self.mha2 = keras.layers.MultiHeadAttention(num_heads=num_heads, key_dim=intermediate_dim, kernel_regularizer=kernel_regularizer, name='decoder_enc_dec_attn')
        self.ffn = keras.Sequential([
            keras.layers.Dense(intermediate_dim, activation="elu", kernel_regularizer=kernel_regularizer, name='decoder_ffn_dense1'),
            keras.layers.Dense(intermediate_dim, kernel_regularizer=kernel_regularizer, name='decoder_ffn_dense2'),
        ], name='decoder_ffn')
        # self.layernorm1 = keras.layers.LayerNormalization(epsilon=1e-6, name='decoder_ln1')
        self.layernorm2 = keras.layers.LayerNormalization(epsilon=1e-6, name='decoder_ln2')
        self.layernorm3 = keras.layers.LayerNormalization(epsilon=1e-6, name='decoder_ln3')
        # self.dropout1 = keras.layers.Dropout(0.4, name='decoder_drop1')
        self.dropout2 = keras.layers.Dropout(Dropout_rate, name='decoder_drop2')
        self.dropout3 = keras.layers.Dropout(Dropout_rate, name='decoder_drop3')

    def call(self, inputs, encoder_output, training=False, return_attention_weights=False):
        # Self-attention over decoder inputs
        # attn1 = self.mha1(query=inputs, value=inputs, key=inputs) 
        # attn1 = self.dropout1(attn1, training=training)
        # out1 = self.layernorm1(attn1 + inputs)

        # Attention over encoder outputs
        attn2 = self.mha2(query=inputs, value=encoder_output, key=encoder_output)
        attn2 = self.dropout2(attn2, training=training)
        out2 = self.layernorm2(attn2 + inputs)

        # Feed-forward
        ffn_output = self.ffn(out2)
        ffn_output = self.dropout3(ffn_output, training=training)

        if return_attention_weights:
            # If attention weights are needed, return them along with the output
            return self.layernorm3(ffn_output + out2), [attn1, attn2]

        return self.layernorm3(ffn_output + out2)

    def compute_output_shape(self, input_shape):
        """
        Computes the output shape of the TransformerDecoder.
        This method is crucial for Keras to build the model summary
        and infer shapes correctly when layers have multiple inputs.

        Args:
            input_shape: A tuple containing the shapes of all inputs to the call method.
                         For TransformerDecoder, it will be (decoder_input_shape, encoder_sequence_shape).
        """
        # Unpack the input shapes
        try:
            decoder_input_shape, encoder_sequence_shape = input_shape
        except:
            decoder_input_shape = input_shape
        
        # The output shape of the decoder typically matches the shape of its
        # primary input sequence (decoder_input_shape).
        # Assuming the sequence length and embedding dimension remain the same.
        return decoder_input_shape

@keras.saving.register_keras_serializable()
class Mesoformer(keras.Model):
    def __init__(self,
                 num_layers=6,
                 d_model=512,
                 num_heads=8,
                 dff=512,
                 embed_dim=64,
                 radiometer_filters=None,
                 num_radiometer_layers=1,
                 radar_filters=None,
                 num_radar_layers=1,
                 num_dense_layers=1,
                 dense_units=None,
                 l1=None,
                 l2=None,
                 Dropout_rate=0.1,
                 attention_dropout=0.1,
                 spatial_dropout=0.1,
                 **kwargs):
        """
        Accepts all possible args from argparse, ignores unknown ones, and sets defaults for all model-relevant args.
        """
        # Remove known model args from kwargs to avoid double-passing
        known_args = [
            'num_layers', 'd_model', 'num_heads', 'dff', 'embed_dim',
            'radiometer_filters', 'num_radiometer_layers',
            'radar_filters', 'num_radar_layers',
            'num_dense_layers', 'dense_units',
            'radiometer_stack_args', 'radar_stack_args', 'dense_stack_args',
            'l1', 'l2', 'Dropout_rate', 'attention_dropout', 'spatial_dropout'
        ]
        filtered_kwargs = {k: v for k, v in kwargs.items() if k in known_args}
        super().__init__(**filtered_kwargs)


        # Probably been too cautious in the model creation process trying to put the model on GPU, we could cut the number of layers initialted by half. 
        self.num_layers = num_layers
        self.d_model = d_model
        self.num_heads = num_heads
        self.dff = dff
        self.embed_dim = embed_dim
        self.radiometer_filters = radiometer_filters
        self.num_radiometer_layers = num_radiometer_layers
        self.radar_filters = radar_filters
        self.num_radar_layers = num_radar_layers
        self.num_dense_layers = num_dense_layers
        self.dense_units = dense_units
        self.l1 = l1
        self.l2 = l2
        self.Dropout_rate = Dropout_rate
        self.attention_dropout = attention_dropout
        self.spatial_dropout = spatial_dropout

        self.extra_args = filtered_kwargs  # Store extra args for reproducibility/debugging

        # Build kernel 
        if self.l1 is not None:
            if self.l2 is not None:
                # if both l1, l2 are given we will use this 
                self.kernel_regularizer = keras.regularizers.l1_l2(l1=self.l1, l2=self.l2)
            else:
                # if only l1 is given we will use this 
                self.kernel_regularizer = keras.regularizers.l1(self.l1)

        elif self.l2 is not None:
            # if only l2 is given we will use this 
            self.kernel_regularizer = keras.regularizers.l2(self.l2)
        else:
            # if neither l1 nor l2 is given we will not use any regularization 
            self.kernel_regularizer = None

        # Lat Lon Embedding layer 
        self.latLon_embedding_encoder = EmbedLatLon(embed_dim=self.embed_dim, max_lat=45.0153, max_lon=-71.7517, min_lat=40.4772, min_lon=-79.7624)
        self.latLon_embedding_decoder = EmbedLatLon(embed_dim=self.embed_dim, max_lat=45.0153, max_lon=-71.7517, min_lat=40.4772, min_lon=-79.7624)

        # Radiometer Stack 
        self.radiometerStack = build_radiometer_stack(num_radiometer_layers=self.num_radiometer_layers,
                                                      radiometer_filters=self.radiometer_filters,
                                                      Dropout_rate=self.spatial_dropout,
                                                      kernel_regularizer=self.kernel_regularizer)

        # Extract radar patch layer 
        self.extract_patch_layer_encoder = ExtractPatchVectorized()
        self.extract_patch_layer_decoder = ExtractPatchVectorized()
        # self.extract_patch_layer = ExtractPatchVectorized()
    
        # Build CNN for the radar data 
        self.radarStack = build_radar_stack(num_radar_layers=self.num_radar_layers,
                                             radar_filters=self.radar_filters,
                                             Dropout_rate=self.spatial_dropout,
                                             kernel_regularizer=self.kernel_regularizer,
                                             )

        self.radarStack1 = build_radar_stack(num_radar_layers=self.num_radar_layers,
                                             radar_filters=self.radar_filters,
                                             Dropout_rate=self.spatial_dropout,
                                             kernel_regularizer=self.kernel_regularizer,
                                             )
        # Concatenate Layers
        self.concat_layer_encoder = keras.layers.Concatenate(name='concat_layer_encoder')
        self.concat_layer_encoder1 = keras.layers.Concatenate(name='concat_layer_encoder1')
        self.concat_layer_decoder = keras.layers.Concatenate(name='concat_layer_decoder')

        # Transformer Encoder and Decoder layers
        self.transformer_encoder_layers = [
            Encoder(num_heads=self.num_heads, intermediate_dim=self.d_model, kernel_regularizer = self.kernel_regularizer , Dropout_rate=self.attention_dropout, name=f'transformer_encoder_{i}')
            for i in range(self.num_layers)
        ]
        self.transformer_decoder_layers = [
            Decoder(num_heads=self.num_heads, intermediate_dim=self.d_model, kernel_regularizer = self.kernel_regularizer , Dropout_rate=self.attention_dropout, name=f'transformer_decoder_{i}')
            for i in range(self.num_layers)
        ]

        # input projection layer 
        self.encoder_input_projection = keras.layers.Dense(self.d_model, name='encoder_input_projection')
        self.decoder_input_projection = keras.layers.Dense(self.d_model, name='decoder_input_projection')

        # Dense layers for the output 
        self.regression_dense = build_dense_stack(num_dense_layers=self.num_dense_layers,
                                        dense_units=self.dense_units,
                                        kernel_regularizer=self.kernel_regularizer,
                                        Dropout_rate=self.Dropout_rate)
        self.classification_dense = build_dense_stack(num_dense_layers=self.num_dense_layers,
                                                      dense_units=self.dense_units,
                                                      kernel_regularizer=self.kernel_regularizer,
                                                      Dropout_rate=self.Dropout_rate)

        # batch normalization layers
        self.encoder_range_bn = keras.layers.BatchNormalization(name='encoder_range_bn')
        self.encoder_no_range_bn = keras.layers.BatchNormalization(name='encoder_no_range_bn')    
        self.radiometer_input_bn = keras.layers.BatchNormalization(name='radiometer_input_bn') 
        self.radar_input_bn = keras.layers.BatchNormalization(name='radar_input_bn')

        # Output layers
        self.output_layer = keras.layers.Dense(1, activation='elu')
        self.classification_layer = keras.layers.Dense(1, activation='sigmoid')

        # Stop Gradient Layers
        self.stop_gradient_layer1 = keras.layers.Lambda(lambda x: tf.stop_gradient(x), output_shape=lambda s: s)
        self.stop_gradient_layer2 = keras.layers.Lambda(lambda x: tf.stop_gradient(x), output_shape=lambda s: s)

    def compute_output_shape(self, input_shape):
        """
        Computes the output shape of the Mesoformer model.
        This is crucial for Keras to build the model summary and infer shapes correctly when layers have multiple inputs.
        
        Args:
            input_shape: A tuple containing the shape of the input to the call method.
                         For Mesoformer, it will be a dictionary with keys 'encoder_range', 'encoder_no_range', 'decoder_input', and 'radar_input'.
        """
        # The output shape of the model would be batch,size, decoder stations, 1 for the rainfall estimates and batch,size, decoder stations, 1 for the classification task.
        # Assuming the input_shape is a dictionary with keys 'encoder_range', 'encoder_no_range', 'decoder_input', and 'radar_input'
        return [input_shape['decoder_input'][0], input_shape['decoder_input'][1], 1], [input_shape['decoder_input'][0], input_shape['decoder_input'][1], 1], [input_shape['decoder_input'][0], input_shape['decoder_input'][1], 1] 

    def build(self, input_shape):
        '''
        The build method is used to create the weights of the layer. 
        since we are using standard keras layers, we don't need to create any weights here.  
        '''
        # We will just call the super class build method to create the weights for all layers. 
        super().build(input_shape)
    
    def get_config(self):
        """
        Returns the configuration of the model.
        This is used for saving and loading the model.
        """
        config = super().get_config()
        config.update({
            'num_layers': self.num_layers,
            'd_model': self.d_model,
            'num_heads': self.num_heads,
            'dff': self.dff,
            'embed_dim': self.embed_dim,
            'radiometer_filters': self.radiometer_filters,
            'num_radiometer_layers': self.num_radiometer_layers,
            'radar_filters': self.radar_filters,
            'num_radar_layers': self.num_radar_layers,
            'num_dense_layers': self.num_dense_layers,
            'dense_units': self.dense_units,
            'l1': self.l1,
            'l2': self.l2,
            'Dropout_rate': self.Dropout_rate,
            'spatial_dropout': self.spatial_dropout,
        })
        return config
    
    @classmethod
    def from_config(cls, config):
        """
        Creates a new instance of the model from its configuration.
        This is used for loading the model.
        """
        return cls(**config)


    def call(self, inputs):


        # Should we define inputs as keras.Input() or just pass the inputs as a dictionary? 
        """        Call method for the Mesoformer model.
        Args:
            inputs: A dictionary containing the following keys:
                - 'encoder_range': Tensor of shape (batch_size, stations, 1) representing the radiometer inputs with range.
                - 'encoder_no_range': Tensor of shape (batch_size, stations, 1) representing the radiometer inputs without range.
                - 'decoder_input': Tensor of shape (batch_size, stations, 1) representing the decoder inputs.
                - 'radar_input': Tensor of shape (batch_size, stations, height, width, channels) representing the radar inputs.
        Returns:
            A tensor of shape (batch_size, stations, 1) representing the output of the model.
        """

        encoder_inputs1 = inputs['encoder_range']
        encoder_inputs2 = inputs['encoder_no_range']
        decoder_inputs = inputs['decoder_input']
        radar_inputs = inputs['radar_input']
        # Inputs for the encoder and decoder pipelines

        # ENCODER PIPELINE:
        # MESONET INPUTS(encoder_inputs2):
        embeds = self.latLon_embedding_encoder(encoder_inputs2)

        # Batch Normalization for the inputs 
        encoder_inputs1 = self.encoder_range_bn(encoder_inputs1)  # Normalize the encoder inputs with range
        encoder_inputs2 = self.encoder_no_range_bn(encoder_inputs2)  # Normalize the encoder inputs without range

        mesonet_inputs = self.concat_layer_encoder([embeds, encoder_inputs2])  # Concatenate the lat lon embeddings with the encoder inputs
        meso_shape = keras.ops.shape(mesonet_inputs)  # Get the shape of the mesonet inputs

        # RADIOMETER INPUTS (encoder_inputs1):
        # Batch Normalization for the radiometer inputs
        encoder_inputs1 = self.radiometer_input_bn(encoder_inputs1)  # Normalize the radiometer inputs
        radio_inputs = self.radiometerStack(encoder_inputs1)
        radio_inputs = keras.ops.squeeze(radio_inputs, axis=-2)  # Remove the extra dimensions
        radio_shape = keras.ops.shape(radio_inputs)  # Get the shape of the radiometer inputs


        # RADAR INPUTS (radar_inputs, encoder_inputs2 has lat/lon information):
        # Batch Normalization for the radar inputs
        # radar_inputs = self.radar_input_bn(radar_inputs)  # Normalize the radar inputs 
        radar_patches = self.extract_patch_layer_encoder(radar_inputs, encoder_inputs2)
        radar_patches = self.radar_input_bn(radar_patches)  # Normalize the radar patches
        radar_features = self.radarStack(radar_patches)
        radar_features = keras.ops.squeeze(radar_features, axis=-2)  # Remove the extra dimensions
        radar_features = keras.ops.squeeze(radar_features, axis=-2)  # Get the shape of the radar

    
        # Concatenate all inputs to build Data token for the Transformer 
        x = self.concat_layer_encoder1([mesonet_inputs, radio_inputs, radar_features])
        # x is encoder tokens

        # If tokens are not of size d_model, we need to reshape them 
        if x.shape[-1] != self.d_model:
            # Reshape the input tokens to match the d_model size 
            x = self.encoder_input_projection(x)  # Project to d_model size
      
        # DECODER PIPELINE: 

        # concat radar features with decoder inputs 
        decoder_embeds = self.latLon_embedding_decoder(decoder_inputs)
        decoder_patches = self.extract_patch_layer_decoder(radar_inputs, decoder_inputs)
        decoder_radar_features = self.radarStack1(decoder_patches)
        decoder_radar_features = keras.ops.squeeze(decoder_radar_features, axis =-2)
        decoder_radar_features = keras.ops.squeeze(decoder_radar_features, axis=-2)  # Remove the extra dimensions

        # Build a decoder token we need to add zeros of shape mesonet and radiometer inputs 
        decoder_shape = keras.ops.shape(decoder_embeds)  # Get the shape of the decoder inputs

        # Create zeros for mesonet and radiometer inputs to match the decoder inputs shape
        batch_size = keras.ops.shape(mesonet_inputs)[0]
        num_decoder_stations = keras.ops.shape(decoder_embeds)[1]
        meso_feat_dim = keras.ops.shape(mesonet_inputs)[-1]
        radio_feat_dim = keras.ops.shape(radio_inputs)[-1]


        meso_zeros = keras.ops.zeros((batch_size, num_decoder_stations, meso_feat_dim), dtype=tf.float32)
        radio_zeros = keras.ops.zeros((batch_size, num_decoder_stations, radio_feat_dim), dtype=tf.float32)

        # print('Shapes of all concats: mesonet: {}, radiometer: {}, radar: {}'.format(meso_zeros.shape, radio_zeros.shape, decoder_radar_features.shape))

        decoder_inputs_combined = self.concat_layer_decoder([decoder_embeds, meso_zeros, radio_zeros, decoder_radar_features])
        # decoder_inputs_combined = self.concat_layer_decoder([decoder_embeds, decoder_radar_features])  # Concatenate the decoder inputs with the radar features
        decoder_token = self.decoder_input_projection(decoder_inputs_combined)  # Ensure the decoder inputs match d_model size


        #---------- TOKEN CREATION COMPLETED ----------- 

        # TRANSFORMER: 
        # Pass through Transformer Encoder
        for _ in range(self.num_layers):
            x = self.transformer_encoder_layers[_](x)

        # print('Transformer Encoder completed')

        # Pass through Transformer Decoder 
        decoder_outputs = self.transformer_decoder_layers[0](decoder_token, x)
        for _ in range(self.num_layers - 1):
            # We need to pass the decoder inputs and the encoder outputs to the decoder
            # The decoder inputs should be the same shape as the encoder outputs    
            decoder_outputs = self.transformer_decoder_layers[_ + 1](decoder_outputs, x)

        # Dense layers for the outputs (split the dense stacks)
        inter_outputs = self.classification_dense(decoder_outputs)
        inter_outputs2 = self.regression_dense(decoder_outputs) 
        # We will have 2 outputs for the dense layers:   
        # 1. Output for the regression task (e.g., Precipitation rate estimation)
        # 2. Output for the classification task (e.g., Rain classification)
        
        # Classification output (sigmoid activation for binary classification)
        out2 = self.classification_layer(inter_outputs)
        # Ensure the output is 0 or 1 for classification task instead of probabilities 
        # out2 = keras.ops.round(out2)  # Round the output to get binary classification (0 or 1) 

        # Regression output 
        out = self.output_layer(inter_outputs2) + 1 # Elu for regression task
        # out = self.output_layer(inter_outputs2)  # Linear activation for regression task 
        # stop the flow of gradients for the classification output 

        nogo_out2 = self.stop_gradient_layer2(out2)  # Stop the flow of gradients for the classification output 
        rnogo_out2 = keras.ops.round(nogo_out2)  # Round the output to get binary classification (0 or 1)

        # Final regression output is the product of the regression output and the classification output 
        reg_out = tf.math.multiply(out, rnogo_out2)  # Multiply the regression output with the classification output to get the final regression output
        # reg_out = out * nogo_out2
        # Squeeze extra output dimensions
        reg_out = keras.ops.squeeze(reg_out, axis=-1)  # Remove the extra channels dimension for regression output
        out2 = keras.ops.squeeze(out2, axis=-1)  # Remove the extra channels dimension for classification output
        out = keras.ops.squeeze(out, axis=-1)  # Remove the extra channels dimension for regression output 

        # Return the outputs as a list
        return [reg_out, out2, out]  # Regression output, classification output, and initial regression output(without multiplication with classification output)

# Can replace these with Dr.Fagg's implementation of CNN stacks if needed.  
def build_radiometer_stack(num_radiometer_layers, radiometer_filters, kernel_regularizer=None, Dropout_rate=0.1): 
    '''
    This function builds the radiometer stack for the Mesoformer model.
    It creates a CNN stack with the specified number of layers and filters.
    
    Args:
        args: The arguments containing the configuration for the radiometer stack.
    
    Returns:
        A keras Sequential model representing the radiometer stack.
    '''
    radiometer_stack = keras.Sequential(name = 'RadiometerCNNStack')
    for i in range(len(radiometer_filters)):
        radiometer_stack.add(keras.layers.Conv2D(filters=radiometer_filters[i], kernel_size=(1, 9), activation='elu', padding='same', kernel_regularizer=kernel_regularizer))
        radiometer_stack.add(keras.layers.SpatialDropout2D(rate=Dropout_rate))
        radiometer_stack.add(keras.layers.Conv2D(filters=radiometer_filters[i], kernel_size=(1, 9), activation='elu', padding='same', kernel_regularizer=kernel_regularizer))
        radiometer_stack.add(keras.layers.MaxPooling2D(pool_size=(1, 2)))
    
    return radiometer_stack

def build_radar_stack(num_radar_layers, radar_filters, kernel_regularizer = None, Dropout_rate=0.1):
    '''
    This function builds the radar stack for the Mesoformer model.
    It creates a CNN stack with the specified number of layers and filters.
    
    Args:
        args: The arguments containing the configuration for the radar stack.
    
    Returns:
        A keras Sequential model representing the radar stack.
    '''
    radar_stack = keras.Sequential()
    for i in range(len(radar_filters)):
        radar_stack.add(keras.layers.Conv3D(filters=radar_filters[i], kernel_size=(1, 3, 3), activation='elu', padding='same', kernel_regularizer=kernel_regularizer))
        radar_stack.add(keras.layers.SpatialDropout3D(rate=Dropout_rate))
        radar_stack.add(keras.layers.Conv3D(filters=radar_filters[i], kernel_size=(1, 3, 3), activation='elu', padding='same', kernel_regularizer=kernel_regularizer))
        radar_stack.add(keras.layers.MaxPooling3D(pool_size=(1, 2, 2)))

    return radar_stack

def build_dense_stack(num_dense_layers, dense_units, kernel_regularizer=None, Dropout_rate=0.1): 
    '''
    This function builds the dense stack for the Mesoformer model.
    It creates a dense stack with the specified number of layers and units.
    
    Args:
        args: The arguments containing the configuration for the dense stack.
    
    Returns:
        A keras Sequential model representing the dense stack.
    '''
    dense_stack = keras.Sequential(name = 'DenseOutputStack')
    for i in range(len(dense_units)):
        dense_stack.add(keras.layers.Dense(units=dense_units[i], activation='elu', kernel_regularizer=kernel_regularizer))
        if i < len(dense_units) - 1:
            dense_stack.add(keras.layers.Dropout(Dropout_rate))

    return dense_stack


# Not Required Anymore with updated implementation. 
def ensure_station_axis(x):
    x_shape = keras.ops.shape(x)
    # Always reshape to [batch, num_stations, features]
    return keras.ops.reshape(x, [x_shape[0], -1, x_shape[-1]])
