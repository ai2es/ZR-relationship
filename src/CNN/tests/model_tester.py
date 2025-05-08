# import tensorflow as tf 
import numpy as np 
import os 
import sys 
sys.path.append(os.path.join(os.path.dirname(sys.path[0])))

from src import *

if __name__ == "__main__":
    
    print("Hello Tester, We are going to test our model on Mesonet and Radar Data!")

    '''
    We will load the mesonet site data and then we will test our model on the test dataset
    Variables Needed
    1. RainFall 5 min  
    
    Other Variables that can be considered from the mesonet site.
    1. Radiometer Data from the mesonet site. 
    2. Temperature Data from the mesonet site.
    3. Air Temperature
    4. Dew Point 
    5. Wind Speed
    6. Wind Direction 
    7. Pressure
    
    
    
    We will also load the radar data and then we will test our model on the test dataset
    Variables Needed
    1. Reflectivity Data
    
    Other Variables that can be considered from the radar data.
    1. Velocity Data
    '''
    radar_pixel = 128 
    mesonet_data = [0, ]
    
    

    