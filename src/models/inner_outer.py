import tensorflow as tf 
import keras 

def inner_outer(input_shape, num_classes): 
    # Define the model 
    mesonet_data = keras.layers.Input(shape = (32,), name = 'Mesonet Data Input')
    # radar_data = keras.layers.Input(shape=(1,), name = 'Radar Data Input')

    # Normalize the data 
    # x = normalizer_mesonet(mesonet_data)

    # Dense Layers 
    x = keras.layers.Dense(32, activation='elu')(mesonet_data)
    x = keras.layers.BatchNormalization()(x) 
    x = keras.layers.Dense(64, activation='elu')(x)
    x = keras.layers.BatchNormalization()(x)  
    x = keras.layers.Dense(16, activation='elu')(x)
    x = keras.layers.BatchNormalization()(x) 
    x = keras.layers.Dense(8, activation='elu')(x) 
    # x = keras.layers.Dense(128, activation='elu')(x) 
    # x = keras.layers.Dense(256, activation='elu')(x) 
    # x = keras.layers.Dense(128, activation='elu')(x) 

    a = keras.layers.Dense(1 , activation='elu', name = 'parameter_a')(x) 
    b = keras.layers.Dense(1 , activation='sigmoid', name = 'parameter_b')(x) 

    # Add an epsilon
    a = a + 101  # elu + 1 
    b = b + 1 + epsilon # elu + 1

    inner_model = keras.Model(inputs=mesonet_data, outputs=[a,b], name = 'Inner_Model')


    # Define the outer model

    input1 = keras.layers.Input(shape=(32,), name = 'Mesonet Data Input')
    input2 = keras.layers.Input(shape=(1,), name = 'Radar Data Input')

    a2 , b2 = inner_model(input1)

    # Z = aR^b

    # Change in units
    # rainfall = (10^(input2/10)/a2)^(1/b2)

    # 10^(input2/10)/a2
    ### Rainfall = tf.math.divide(tf.math.pow(10.0, tf.math.divide(input2,10.0)), a2)

    # Divide input by 10

    Rainfall = 10**(input2/10.0)/a2

    # inter^(1/b2)
    Rainfall = Rainfall**(1.0/b2)

    # Convert mm/hr to mm/5min 
    Rainfall = Rainfall/12 

    # OLD 
    # intermediate = tf.math.divide(input2,a2)
    # Rainfall = tf.math.pow(intermediate, tf.math.divide(1.0,b2))

    # Rainfall = (tf.math.log(input2) - tf.math.log(a2))/b2


    outer_model = keras.Model(inputs=[input1, input2], outputs=Rainfall, name = 'Outer_Model') 