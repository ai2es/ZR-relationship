import keras
from keras.layers import Layer 
from keras.layers import Dense, Embedding, LayerNormalization, MultiHeadAttention 
import tensorflow as tf 

class Encoder(Layer):
    def __init__(self, d_model = 512, num_heads = 4, dff = 2048, num_layers = 6, dropout_rate= 0.1):
        super(Encoder, self).__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.dff = dff
        self.num_layers = num_layers
        self.dropout_rate = dropout_rate

        self.attention = MultiHeadAttention(num_heads, d_model)
        self.ffn = Dense(dff, activation='elu')
        self.layernorm0 = LayerNormalization(epsilon=1e-6)
        self.layernorm1 = LayerNormalization(epsilon=1e-6)
        self.layernorm2 = LayerNormalization(epsilon=1e-6)
        self.dff_dmodel = Dense(d_model)
        self.dropout1 = keras.layers.Dropout(dropout_rate)
        self.dropout2 = keras.layers.Dropout(dropout_rate)

    def call(self, inputs):
        # Self-attention
        inputs = self.layernorm0(inputs)
        inputs = self.dropout1(inputs)
        attn_output = self.attention(inputs, inputs)
        out1 = self.layernorm1(inputs + attn_output)

        # Feed-Forward network
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output)
        ffn_output = self.dff_dmodel(ffn_output)
        out2 = self.layernorm2(out1 + ffn_output)
        return out2 
    
    def compute_output_shape(self, input_shape):
        # Compute the output shape of the layer 
        batch_size, seq_length, d_model = input_shape
        return (batch_size, seq_length, d_model)

    # def build(self, input_shape):
    #     # Build the model 
    #     self.attention.build(input_shape, input_shape) 
    #     self.ffn.build(input_shape)
    #     self.dff_dmodel.build(self.ffn.compute_output_shape(input_shape))
    #     self.layernorm0.build(input_shape)
    #     self.layernorm1.build(input_shape)
    #     self.layernorm2.build(input_shape)
    #     self.dropout1.build(input_shape)
    #     self.built = True 
    #     return self 
    
class Decoder(Layer):
    def __init__(self, d_model = 512, num_heads = 4, dff = 2048, num_layers = 6, dropout_rate=0.1):
        super(Decoder, self).__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.dff = dff
        self.num_layers = num_layers
        self.dropout_rate = dropout_rate    

        self.causalattention = MultiHeadAttention(num_heads, d_model)
        self.crossattention = MultiHeadAttention(num_heads, d_model)
        self.ffn = Dense(dff, activation='elu') 
        self.dff_dmodel = Dense(d_model)
        self.layernorm0 = LayerNormalization(epsilon=1e-6)
        self.layernorm1 = LayerNormalization(epsilon=1e-6)
        self.layernorm2 = LayerNormalization(epsilon=1e-6)
        self.layernorm3 = LayerNormalization(epsilon=1e-6)

    def call(self, inputs, context):
        # Self-attention
        x = self.layernorm0(inputs)
        x = self.causalattention(x, x)
        x = self.layernorm1(inputs + x)

        # Cross-attention
        x1 = self.crossattention(x, context)
        x = self.layernorm2(x1 + x)
        # Feed-Forward network
        x1 = self.ffn(x)
        x1 = self.dff_dmodel(x1)
        x = self.layernorm3(x1 + x) 

        # x = self.dropout1(x) 

        # inputs = self.layernorm0(inputs)
        # inputs = self.dropout1(inputs)
        return x 
    def compute_output_shape(self, input_shape): 
        # Compute the output shape of the layer 
        batch_size, seq_length, d_model = input_shape
        return (batch_size, seq_length, d_model) 

class Transformer(keras.Model):
    def __init__(self, d_model = 512, num_heads = 4, dff = 2048, num_layers = 6, dropout_rate=0.1, batch_size = 32, history_length = 10):  
        super(Transformer, self).__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.dff = dff
        self.num_layers = num_layers
        self.dropout_rate = dropout_rate
        self.batch_size = batch_size 
        self.history_length = history_length

        self.embedding = Dense(d_model)  #Change the embedding to be an embedding layer 
        self.encoder_stack = [Encoder(d_model, num_heads, dff, num_layers, dropout_rate) for _ in range(num_layers)]
        self.decoder_stack = [Decoder(d_model, num_heads, dff, num_layers, dropout_rate) for _ in range(num_layers)]
        
        # self.decoder = Dense(d_model) 
        self.final_layer = Dense(1)
        # self.dropout = keras.layers.Dropout(dropout_rate) 
    
    def call(self, inputs):

        # split inputs into encoder and decoder inputs 
        

        # Embedding 
        input1 = inputs[0]
        input2 = inputs[1]

        #get lat and lon from input1 
        lat = input1[:, :, 0] 
        lon = input1[:, :, 1] 

        inputs = tf.concat([lat, lon], axis=-1)
        
        x = self.embedding(inputs) 
        context = self.embedding(input2)
        # x *= tf.math.sqrt(tf.cast(self.d_model, tf.float32))
        # x = self.dropout(x)
        # Encoder
        for i in range(self.num_layers):
            x = self.encoder_stack[i](x)
        
        # Decoder  
        for i in range(self.num_layers):
            x = self.decoder_stack[i](x, context)

        # x = self.dropout(x)
        # x = self.decoder(x)
        x = self.final_layer(x)
        
        return x
