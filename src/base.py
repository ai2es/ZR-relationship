#### IMPORTS ####
import stat
import numpy as np
import pandas as pd
import os 
import tensorflow as tf 
import keras 
import argparse
from tensorflow.python.client import device_lib
import xarray as xr
import wandb

####### CURRENTLY USING run_model.py or run_nn.py TO RUN THE CODE #######
# TODO: Clean up the code and make it more modular, make this base file the main file to run the code.  

def create_parser():
    '''
    This function will help create the parser for the command line arguments. 
    '''
    parser = argparse.ArgumentParser(description='Run a Model.', fromfile_prefix_chars='@')
    
    # Basic Arguments for what to run in the model. 
    
    parser.add_argument('--year', type=str, default = '2016', help='Year to run the model for.')
    
    ## Mesonet Arguments 
    parser.add_argument('--station', type=str, help='Station Name', required=True)
    parser.add_argument('--mesonet_base_path', type=str,default='/home/vishnupk/ai2es/vishnupk/mesonet/stations', help='Path to the mesonet data.')
    
    ## Radiometer Arguments 
    parser.add_argument('--radiometer', action='store_true', help='Use radiometer data.')
    parser.add_argument('--radiometer_base_path', type=str, help='Path to the radiometer data.')
    
    # Experiment Arguments 
    parser.add_argument('--nogo', action='store_true', help='Do not run the model.')


    return parser.parse_args()

def check_args(args):
    '''
    This function will check the arguments and make sure they are correct. 
    '''
    # TODO: Add more checks for the arguments.
    
    return args

def build_run_name(args):
    '''
    This function will build the run name for the model. 
    '''
    #TODO: Add more to the run name.
    
    name = args.station
    
    return name

#### IMPORT DATA FUNCTIONS #### 

def load_data(args):
    '''
    This function will load the data for the experiment. 
    '''
    # Radiometer stations list
    
    radiometer_stations = ['ALBA', 'BELL', 'BRON', 'BUFF', 'CHAZ', 'CLYM', 
                           'EHAM', 'JORD', 'OWEG', 'QUEE','REDH', 'STAT', 
                           'STON', 'SUFF', 'TUPP','WANT', 'WEBS']
    
    # Load the mesonet data and get radar data for it 
    print('Loading the mesonet data...') 
    
    m_files = []
    
    for path, subdirs, files in os.walk(args.mesonet_base_path):
        for name in files:
            if name.endswith('.nc'):
                m_files.append(os.path.join(path, name))
     
    m_files = sorted(m_files)
    mesonet_data = xr.open_mfdataset(m_files).sel(station=args.station)
    
    # Load the mesonet data 
    

    if args.radiometer:
        if args.station in radiometer_stations:
            print('The station is in the radiometer data...') 
            
            
            

### DATA FILTERING FUNCTIONS ### 


### EXECTUTION FUNCTIONS ###

def execute_exp(args):
    '''
    This function will execute the experiment. 
    '''
    # Load the data
    print('Loading the data...')
    ds = load_data(args)
    
    # Filter the data
    print('Filtering the data...')
    
    # Run the model
    print('Running the model...')
    
    # Save the model
    print('Saving the model...')
    
    # Save the results
    print('Saving the results...')
    
    return None


if __name__ == "__main__":
    '''
    Program execution starts here.
    '''
    
    # Create the parser for the command line arguments. 
    args = create_parser() 
    
    # In case the args are not set from file, it will retry to set args from the parser
    if args is None:
        args = create_parser()
    
    # Check the arguments to make sure they are correct and make changes if necessary. 
    args = check_args(args)
    print(args)
    
    
    #Initialize Weights and Biases 
    
    run_name = build_run_name(args)
    tag_list =[args.station]
    print(run_name)
    
    # run = wandb.init(project='ZR', 
    #            entity='ai2es',
    #            name=run_name, 
    #            dir='/scratch/vishnupk/wandb', 
    #            config=args,
    #            job_type='Model Training',
    #            tags=tag_list
    #            )
        
    # use GPU if available 
    
    print(device_lib.list_local_devices())
    
    physical_devices = tf.config.experimental.list_physical_devices('GPU') 
    if physical_devices:
        print('GPU Available:', tf.config.list_physical_devices('GPU')) 
        tf.config.experimental.set_memory_growth(physical_devices[0], True) 
    else:
        print('No GPU Available...') 
    
    if not args.nogo:
        # Run the model
        
        print('Running the model...')
        execute_exp(args)
    
    # run.finish()
    
    