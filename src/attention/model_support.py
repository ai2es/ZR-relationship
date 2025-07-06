import tensorflow as tf 
import numpy as np 
import keras
from keras.layers import Layer 
from keras_hub.layers import TransformerEncoder, TransformerDecoder



# I am developing a transformer model with a CNN head and a dense tail. 
# This file will try to encompass all the files needed for the model.
# Custom keras layers and functions have to be serializable to save and load the model. 
# So we will use the @keras.saving.register_keras_serializable() decorator to register the custom layers. 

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
        return (input_shape[0], input_shape[1], self.embed_dim * 2)

    def call(self, inputs):
        '''
        Call the EmbedLatLon layer.

        Args:
            inputs: A tensor of shape (batch_size, stations, 2) where the last dimension contains [lat, lon].

        Returns:
            A tensor of shape (batch_size, stations, embed_dim) representing the embedded lat and lon.

        '''
        # Split the inputs into lat and lon
        lats = tf.gather(inputs, indices=[0], axis=-1)
        lons = tf.gather(inputs, indices=[1], axis=-1)

        # print the shapes of lats and lons 
        # print('Lats shape: ', lats.shape)
        # print('Lons shape: ', lons.shape)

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
    def __init__(self, patch_size=(32, 32), start_lat = 45.015 , start_lon = -79.755, spacing = 0.01, **kwargs):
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
        # Assumes data to be (batch_size, stations, patches)
        return (input_shape[0], input_shape[1], self.patch_size[0], self.patch_size[1])

    def call(self, inputs, lat_lon_inputs):
        '''
        Call the extract_patch layer.

        Args:
            inputs: A tensor of shape (batch_size, height, width, channels) representing the radar data.
            lat_lon_inputs: A tensor of shape (batch_size, stations, 2) where the last dimension contains [lat, lon].

        Returns:
            A tensor of shape (batch_size, stations, patch_size[0], patch_size[1], channels) representing the extracted patches.

        '''
        # Shapes not working with symbolic tensors
        radar_data = inputs 
        batch_size = radar_data.shape[0]  # Get the batch size from the radar data shape
        stations = lat_lon_inputs.shape[1]  # Get the number of stations from the lat_lon inputs shape
        channels = radar_data.shape[-1]  # Get the number of channels from the radar data shape

        # Initialize an empty list to store the patches
        patches = []

        # Patch_size 
        patch_idx = self.patch_size[0]//2
        patch_idx = tf.cast(patch_idx, tf.int32) 

        # Updated to handle multiple batches at the same time, still need to loop over stations. 
        
        batch_patches = []
        for j in range(stations):
            lon = tf.gather(lat_lon_inputs[0, j, :], indices=[1], axis=-1)  # Get lat lon for the 1st batch only 
            lat = tf.gather(lat_lon_inputs[0, j, :], indices=[0], axis=-1)  

            # print(f'Batch {i}, Station {j}: Lat {lat.numpy()}, Lon {lon.numpy()}')

            # Calculate the pixel indices based on the lat lon and spacing
            lat_idx = tf.math.abs((lat - self.start_lat)//self.latspacing)
            lon_idx = tf.math.abs((lon - self.start_lon)//self.lonspacing)

            # print(f'Extracting patch for batch {i}, station {j} at lat {lat.numpy()}, lon {lon.numpy()} -> indices ({lat_idx.numpy()}, {lon_idx.numpy()})') 
            lat_idx = tf.cast(lat_idx, tf.int32)
            lon_idx = tf.cast(lon_idx, tf.int32)
            # Extract the patch
            # patch = radar_data[i,0:32,0:32,:]
            # patch = radar_data[i, j, lat_idx - patch_idx:lat_idx + patch_idx, lon_idx - patch_idx:lon_idx + patch_idx, :]
            # Convert indices to scalar integers for slicing
            # lat_idx_int = int(lat_idx.numpy().squeeze())
            # lon_idx_int = int(lon_idx.numpy().squeeze())
            patch = radar_data[:, lat_idx[0] - patch_idx: lat_idx[0] + patch_idx, lon_idx[0] - patch_idx: lon_idx[0] + patch_idx, :]


            # print(f'Extracted patch shape for batch {i}, station {j}: {patch.shape}')
            batch_patches.append(patch)
        
        # Stack the patches to create a tensor of shape (batch_size, stations, patch_size[0], patch_size[1], channels)

        return tf.stack(batch_patches, axis=1)  # Stack along the station axis


        # dummy patch for testing the model building functionality 
        # dummy_patch = tf.zeros((batch_size, stations, self.patch_size[0], self.patch_size[1], channels), dtype=tf.float32)
        # return dummy_patch 

@keras.saving.register_keras_serializable()
class Encoder(keras.layers.Layer):
    """
    Transformer Encoder block. 
    """
    def __init__(self, num_heads, intermediate_dim, **kwargs):
        super().__init__(**kwargs)
        self.mha = keras.layers.MultiHeadAttention(num_heads=num_heads, key_dim=intermediate_dim, name='encoder_mha')
        self.ffn = keras.Sequential([
            keras.layers.Dense(intermediate_dim, activation="elu", name='encoder_ffn_dense1'),
            keras.layers.Dense(intermediate_dim, name='encoder_ffn_dense2'),
        ], name='encoder_ffn')
        self.layernorm1 = keras.layers.LayerNormalization(epsilon=1e-6, name='encoder_ln1')
        self.layernorm2 = keras.layers.LayerNormalization(epsilon=1e-6, name='encoder_ln2')
        self.dropout1 = keras.layers.Dropout(0.1, name='encoder_drop1')
        self.dropout2 = keras.layers.Dropout(0.1, name='encoder_drop2')

    def call(self, inputs, training=False):
        attn_output = self.mha(query=inputs, value=inputs, key=inputs)
        attn_output = self.dropout1(attn_output, training=training)
        # Add & Norm
        proj_input = self.layernorm1(inputs + attn_output)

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
    def __init__(self, num_heads, intermediate_dim, **kwargs):
        super().__init__(**kwargs)
        self.mha1 = keras.layers.MultiHeadAttention(num_heads=num_heads, key_dim=intermediate_dim, name='decoder_self_attn')
        self.mha2 = keras.layers.MultiHeadAttention(num_heads=num_heads, key_dim=intermediate_dim, name='decoder_enc_dec_attn')
        self.ffn = keras.Sequential([
            keras.layers.Dense(intermediate_dim, activation="elu", name='decoder_ffn_dense1'),
            keras.layers.Dense(intermediate_dim, name='decoder_ffn_dense2'),
        ], name='decoder_ffn')
        self.layernorm1 = keras.layers.LayerNormalization(epsilon=1e-6, name='decoder_ln1')
        self.layernorm2 = keras.layers.LayerNormalization(epsilon=1e-6, name='decoder_ln2')
        self.layernorm3 = keras.layers.LayerNormalization(epsilon=1e-6, name='decoder_ln3')
        self.dropout1 = keras.layers.Dropout(0.1, name='decoder_drop1')
        self.dropout2 = keras.layers.Dropout(0.1, name='decoder_drop2')
        self.dropout3 = keras.layers.Dropout(0.1, name='decoder_drop3')

    def call(self, inputs, encoder_output, training=False, return_attention_weights=False):
        # Self-attention over decoder inputs
        attn1 = self.mha1(query=inputs, value=inputs, key=inputs)
        attn1 = self.dropout1(attn1, training=training)
        out1 = self.layernorm1(attn1 + inputs)

        # Attention over encoder outputs
        attn2 = self.mha2(query=out1, value=encoder_output, key=encoder_output)
        attn2 = self.dropout2(attn2, training=training)
        out2 = self.layernorm2(attn2 + out1)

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
    def __init__(self, jp_args, *args, **kwargs):
        super(Mesoformer, self).__init__(*args, **kwargs)
        
        self.num_layers = jp_args.num_layers
        self.d_model = jp_args.d_model 
        self.num_heads = jp_args.num_heads 
        self.dff = jp_args.dff
        self.embed_dim = jp_args.embed_dim 

        
        # Lat Lon Embedding layer 
        self.latLon_embedding = EmbedLatLon(embed_dim=self.embed_dim, max_lat=45.0153, max_lon=-71.7517, min_lat=40.4772, min_lon=-79.7624)

        # Radiometer Stack 
        self.radiometerStack = build_radiometer_stack(args = jp_args) 
     
        # Extrat radar patch layer 
        self.extract_patch_layer = ExtractPatch()
    
        # Build CNN for the radar data 
        self.radarStack = build_radar_stack(args = jp_args)

        # Transformer Encoder and Decoder layers

        self.transformer_encoder_layers = [
            Encoder(num_heads=self.num_heads, intermediate_dim=self.d_model, name=f'transformer_encoder_{i}')
            for i in range(self.num_layers)
        ]
        self.transformer_decoder_layers = [
            Decoder(num_heads=self.num_heads, intermediate_dim=self.d_model, name=f'transformer_decoder_{i}')
            for i in range(self.num_layers)
        ]

        # self.transformer_encoder = TransformerEncoder(num_heads=self.num_heads, intermediate_dim=self.d_model)
        # self.transformer_decoder = TransformerDecoder(num_heads=self.num_heads, intermediate_dim=self.d_model)

        # input projection layer 
        self.encoder_input_projection = keras.layers.Dense(self.d_model, name='encoder_input_projection')
        self.decoder_input_projection = keras.layers.Dense(self.d_model, name='decoder_input_projection')
        # Decoder zero padding layer 
        # self.decoder_zero_padding = keras.layers.ZeroPadding1D(name='decoder_zero_padding') 

        # Dense layers for the output 
        self.dense = build_dense_stack(args=jp_args)
        # Output layers
        self.output_layer = keras.layers.Dense(1, activation='elu')
        self.classification_layer = keras.layers.Dense(1, activation='sigmoid')

    def build(self, input_shape):
        '''
        The build method is used to create the weights of the layer. 
        since we are using standard keras layers, we don't need to create any weights here.  
        '''
        # We will just call the super class build method to create the weights for all layers. 
        super().build(input_shape)
    
        
    def call(self, inputs):
        encoder_inputs1 = inputs['encoder_range']
        encoder_inputs2 = inputs['encoder_no_range']
        decoder_inputs = inputs['decoder_input']
        radar_inputs = inputs['radar_input']

        # ENCODER PIPELINE:
        # print('Going through Encoder Pipeline...')

        # MESONET INPUTS(encoder_inputs2):
        embeds = self.latLon_embedding(encoder_inputs2) 
        mesonet_inputs = tf.concat([embeds, encoder_inputs2], axis = -1)  # Concatenate the lat lon embeddings with the encoder inputs
        meso_shape = tf.shape(encoder_inputs2)
        # print('Mesonet Pipeline completed')

        # RADIOMETER INPUTS (encoder_inputs1):
        radio_inputs = self.radiometerStack(encoder_inputs1)
        radio_inputs = tf.squeeze(radio_inputs)  # Remove the extra dimensions
        radio_shape = tf.shape(radio_inputs)
        # print('Radiometer Pipeline completed')

        # RADAR INPUTS (radar_inputs, encoder_inputs2 has lat/lon information):
        radar_patches = self.extract_patch_layer(radar_inputs, encoder_inputs2)
        radar_features = self.radarStack(radar_patches)
        radar_features = tf.squeeze(radar_features) 
        # print('Radar Pipeline completed')

        # Concatenate all inputs to build input tokens for the Transformer 
        x = tf.concat([mesonet_inputs, radio_inputs, radar_features], axis=-1)  # Concatenate along the last dimension
        # print('Concatenated all Encoder inputs')

        # x is encoder tokens

        # If tokens are not of size d_model, we need to reshape them 
        if x.shape[-1] != self.d_model:
            # Reshape the input tokens to match the d_model size 
            x = self.encoder_input_projection(x)  # Project to d_model size
        
        # or we could add zeros to the input tokens to match the d_model size 
        # if x.shape[-1] < self.d_model:
        #     padding = self.d_model - x.shape[-1]
        #     x = keras.layers.ZeroPadding1D(padding)(x)
        # print('Encoder Tokens created')


        # DECODER PIPELINE: 
        # print('Going through Decoder Pipeline...')

        # concat radar features with decoder inputs 
        decoder_embeds = self.latLon_embedding(decoder_inputs) 
        decoder_patches = self.extract_patch_layer(radar_inputs, decoder_inputs)
        decoder_radar_features = self.radarStack(decoder_patches)
        decoder_radar_features = tf.squeeze(decoder_radar_features) 

        decoder_embeds = ensure_station_axis(decoder_embeds)
        decoder_radar_features = ensure_station_axis(decoder_radar_features)

        # print('Decoder Radar features completed')

        # Combine decoder inputs with radar features 
        # We want to match the decoder embeds shape to that of mesonet + radiometer inputs 

        # padded_decoder_embeds = keras.layers.ZeroPadding1D()(decoder_embeds)

        # Build a decoder token we need to add zeros of shape mesonet and radiometer inputs 
        decoder_shape = tf.shape(decoder_embeds)
        print('Decoder shape: ', decoder_shape[0])
        print('Meso shape: ', meso_shape[-1])
        print('Radio shape: ', radio_shape[-1]) 
        meso_zeros = tf.zeros((meso_shape[0], decoder_shape[1], meso_shape[-1]), dtype =tf.float32)
        radio_zeros = tf.zeros((radio_shape[0], decoder_shape[1], radio_shape[-1]), dtype =tf.float32) 

        # print('Shapes of all concats: mesonet: {}, radiometer: {}, radar: {}'.format(meso_zeros.shape, radio_zeros.shape, decoder_radar_features.shape))

        decoder_inputs_combined = tf.concat([decoder_embeds, meso_zeros, radio_zeros, decoder_radar_features], axis=-1)  # Concatenate along the last dimension 

        decoder_token = self.decoder_input_projection(decoder_inputs_combined)  # Ensure the decoder inputs match d_model size

        # print('Decoder Tokens created')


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
        # print('Transformer Decoder completed')
        # Flatten and apply dense layers
        # (batch_size, 1 , d_model)
        # inter_outputs = keras.layers.Flatten()(decoder_outputs)
        # print('Flattened Decoder outputs')
        # Dense layers for output 
        inter_outputs = self.dense(decoder_outputs)
        # print('Dense layers applied to Decoder outputs') 
        # We will have 2 outputs for the dense layers: 
        # 1. Output for the regression task (e.g., Precipitation rate estimation)
        # 2. Output for the classification task (e.g., Rain classification)
        
        # (batch_size, 1, Dense)

        # Classification output
        out2 = self.classification_layer(inter_outputs)

        # Regression output 
        out = self.output_layer(inter_outputs) + 1
        
        # stop the flow of gradients for the classification output 
        nogo_out2 = keras.layers.Lambda(lambda x: tf.stop_gradient(x))(out2) 

        # Final regression output is the product of the regression output and the classification output 
        reg_out = out * nogo_out2


        print('Outputs created')

        # Return the outputs as a list
        return [reg_out, out2]

def build_radiometer_stack(args): 
    '''
    This function builds the radiometer stack for the Mesoformer model.
    It creates a CNN stack with the specified number of layers and filters.
    
    Args:
        args: The arguments containing the configuration for the radiometer stack.
    
    Returns:
        A keras Sequential model representing the radiometer stack.
    '''
    radiometer_stack = keras.Sequential(name = 'RadiometerCNNStack')
    for i in range(args.num_radiometer_layers):
        radiometer_stack.add(keras.layers.Conv2D(filters=args.radiometer_filters[i], kernel_size=(1, 9), activation='elu', padding='same'))
        radiometer_stack.add(keras.layers.MaxPooling2D(pool_size=(1, 2)))
    
    return radiometer_stack

def build_radar_stack(args):
    '''
    This function builds the radar stack for the Mesoformer model.
    It creates a CNN stack with the specified number of layers and filters.
    
    Args:
        args: The arguments containing the configuration for the radar stack.
    
    Returns:
        A keras Sequential model representing the radar stack.
    '''
    radar_stack = keras.Sequential(name = 'RadarCNNStack')
    for i in range(args.num_radar_layers):
        radar_stack.add(keras.layers.Conv3D(filters=args.radar_filters[i], kernel_size=(1, 3, 3), activation='elu', padding='same'))
        radar_stack.add(keras.layers.MaxPooling3D(pool_size=(1, 2, 2)))
    

    return radar_stack

def build_dense_stack(args): 
    '''
    This function builds the dense stack for the Mesoformer model.
    It creates a dense stack with the specified number of layers and units.
    
    Args:
        args: The arguments containing the configuration for the dense stack.
    
    Returns:
        A keras Sequential model representing the dense stack.
    '''
    dense_stack = keras.Sequential(name = 'DenseOutputStack')
    for i in range(args.num_dense_layers):
        dense_stack.add(keras.layers.Dense(units=args.dense_units[i], activation='elu'))
    
    return dense_stack

@tf.function
def ensure_station_axis(x):
    x_shape = tf.shape(x)
    # Always reshape to [batch, num_stations, features]
    return tf.reshape(x, [x_shape[0], -1, x_shape[-1]])