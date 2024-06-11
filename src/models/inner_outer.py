import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers 
import numpy as np
import pandas as pd 
import os 
import sys 
sys.path.append('./') 
# https://jamboard.google.com/d/1CgyqE5D9gwwfwtZ-8IZ4Pz-ubbondFEWnWQg6tn4MBc/viewer?f=0
# https://arm-doe.github.io/pyart/API/generated/pyart.util.get_field_location.html


# Simple model 
mesonet_inputs = keras.Input(shape=(128, 128, 1), name='mesonet_input')

# radar inputs 
reflectivity_input = keras.Input(shape=(128, 128, 1), name='reflectivity_input')
z = layers.Conv2D(32,3, activation = 'elu')(reflectivity_input) 

# general stack 
x = layers.Conv2D(32, 3, activation='elu')(mesonet_inputs)

# a stack 
a = layers.Dense(1, activation = 'elu')(x)
a = a + 1
# b stack 
b = layers.Dense(1, activation = 'elu')(x)
b = b + 1

# Considering Z over mesonet station we get a scalar value of R(Rainfall)
R = (tf.math.log(z) - tf.math.log(a))/b 

  

inner_model = keras.Model(inputs= mesonet_inputs, outputs=[a, b])

outer_model = keras.Model(inputs = [mesonet_inputs,reflectivity_input], outputs = [R, inner_model(mesonet_inputs)])

