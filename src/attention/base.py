import tensorflow as tf 
import numpy as np 
import pandas as pd 
import xarray as xr 
import argparse 
import os 
import wandb 

 
# Arguments
def create_parser():
    '''
    This is the function that creates the argument parser for the script.
    It uses argparse to create a command line interface for the script. 
    The arguments are used to configure the training of the model.  
    '''
    parser = argparse.ArgumentParser(description='Train a Transformer model on mesonet dataset.', fromfile_prefix_chars='@') 

    parser.add_argument('--data_dir', type=str, default='data/mesonet', help='Directory containing the dataset')

    return parser.parse_args()  

def check_args(args):
    '''
    This function checks the arguments passed to the script and makes sure they are correct. 
    It also makes changes to the arguments if necessary. 
    '''
    # Check if the data directory exists 
    if not os.path.exists(args.data_dir):
        raise ValueError(f"Data directory {args.data_dir} does not exist. Please check the path and try again.") 
    
    return args

def build_run_name(args): 
    '''
    This function builds the run name for the experiment. 
    The run name is used to identify the experiment in Weights and Biases. 
    '''
    run_name = f"Transformer_{args.data_dir.split('/')[-1]}_{args.data_dir.split('/')[-2]}"
    
    return run_name

def build_run_tags(args): 
    '''
    This function builds the tags for the run. 
    The tags are used to identify the experiment in Weights and Biases. 
    '''
    tag_list = []
    
    # Add tags based on the arguments
    if args.data_dir:
        tag_list.append(args.data_dir.split('/')[-1])
        
    return tag_list 

def execute_exp(args): 
    '''
    This function executes the experiment. 
    It loads the data, trains the model and evaluates the model. 
    '''
    # Load the data
    data = xr.open_dataset(args.data_dir)
    
    print(data) 
    
    return None 

# Program execution starts here 
if __name__ == "__main__":
    '''
    Program execution starts here.
    '''
    
    # Create the parser for the command line arguments. 
    args = create_parser() 
    
    # Check the arguments to make sure they are correct and make changes if necessary. 
    args = check_args(args)
    print(args)
    
    
    #Initialize Weights and Biases 
    
    run_name = build_run_name(args)
    tag_list = build_run_tags(args)
    
    print(run_name)
    
    run = wandb.init(project='ZR', 
               entity='ai2es',
               name=run_name, 
               dir='/scratch/vishnupk/wandb', 
               config=args,
               job_type='Test',
               tags=tag_list
               )
        
    # use GPU if available 
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
    # Restrict TensorFlow to only use the first GPU
        try:
            tf.config.set_visible_devices(gpus[0], 'GPU')
            logical_gpus = tf.config.list_logical_devices('GPU')
            print(len(gpus), "Physical GPUs,", len(logical_gpus), "Logical GPU")
        except RuntimeError as e:
            # Visible devices must be set before GPUs have been initialized
            print(e)
    
    if not args.nogo:
        # Run the model
        
        print('Executing...')
        execute_exp(args)
    
    run.finish()
    