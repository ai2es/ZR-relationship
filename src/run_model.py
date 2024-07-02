import pandas as pd 
import numpy as np
# import keras
# import tensorflow as tf 
import wandb
import matplotlib.pyplot as plt 
import argparse

def create_parser():
    '''
    Create an argument parser to take inputs from a file. 
    '''
    
    parser = argparse.ArgumentParser(description='Read the config from the data file', fromfile_prefix_chars='@')
    
    
    # Input file arguments
    parser.add_argument('--year', type=int, default=2021, help='Year of the data')
    parser.add_argument('--station', type=str, default='VOOR', help='Station name')
    parser.add_argument('--data_path', type=str, default='/home/vishnupk/ai2es/vishnupk/dataset/', help='Set the path to where data is saved')
    
    # ZR model arguments 
    parser.add_argument('--set_a', type=bool, default=False, help='Set A to be a constant for ZR model')
    parser.add_argument('--set_b', type=bool, default=False, help='Set B to be a constant for ZR model') 
    parser.add_argument('--a_value', type=float, default=None, help='Value of A for ZR model')
    parser.add_argument('--b_value', type=float, default=None, help='Value of B for ZR model') 
    
    return parser.parse_args()


def check_args(args):
    
    # Station should always be in upper case.  
    args.station = args.station.upper() 
    
    # Check if the year is valid 
    if args.year < 1900 or args.year > 2025:
        raise ValueError('Year should be between 1900 and 2025') 
    
    # Check if set_a or set_b is set 
    if args.set_a and args.set_b:
        raise ValueError('Both set_a and set_b cannot be set, This will result in No trainable parameters!') 
    
    # Check if a_value and b_value are set 
    if args.set_a and args.a_value is None:
        raise ValueError('If set_a is set, a_value should also be set') 
    
    if args.set_b and args.b_value is None:
        raise ValueError('If set_b is set, b_value should also be set') 
    
    return args 

def preprocess_data(rainy_days):
    '''

    Preprocess the data by removing the rows with missing values and computing the composite reflectivity.
    Add positional encoding for time of year and time of day.  

    '''

    # replace all nan values with -999 
    rainy_days.fillna(-999, inplace=True)

    # Create an encoder for time of year and time of day
    rainy_days['time_in_year']= np.sin(rainy_days.index.dayofyear/365.25) 
    rainy_days['time_in_day'] = np.sin(rainy_days.index.hour/24 + rainy_days.index.minute/(24*60) + rainy_days.index.second/(24*60*60))

    # Compute the composite reflectivity
    rainy_days.loc[:,'max_reflectivity'] = rainy_days['reflectivity'].apply(lambda x: np.nanmax(x))

    return rainy_days

def load_data(args): 
    '''
    Load the data for the given station and year. 
    '''
    
    # Load the data 
    data_path = args.data_path + f'{args.station}_{args.year}.pkl'
    data = pd.read_pickle(data_path)
    
    # Check the data shape
    print(f'The loaded data is of shape :{data.shape}')
    
    return data

def filter_data(rainy_days):
    '''
    Filter the data to remove the columns that are not needed for training. 
    '''
    x_features = rainy_days.columns
    
    # Drop the columns from the data. 
    x_features = x_features.drop(['station', 'lat', 'lon', 'precip',
                                  'precip_max_intensity', 'precip_total', 'reflectivity'])
     
    return rainy_days[x_features]

def make_X_y(df):
    '''
    Split the data into X and Y. 
    '''
    y = df['precip_rate']* 12 # Convert from mm to mm/hr 
    X = df.drop(['precip_rate'], axis =1)
    return X, y

def split_data(X, test_size=0.2, val_size=None):
    '''
    Split the data into training and testing data. 
    '''
    
    # Split the data into training and testing data

    if val_size:
        train_data = X.sample(frac=1-test_size-val_size, random_state=42) 
        test_data = X.drop(train_data.index)
        val_data = test_data.sample(frac=val_size/(test_size+val_size), random_state=42)
        test_data = test_data.drop(val_data.index)

        print(train_data.shape, val_data.shape, test_data.shape)
        X_train, y_train = make_X_y(train_data)
        X_val, y_val = make_X_y(val_data)
        X_test, y_test = make_X_y(test_data) 

        return X_train, y_train, X_val, y_val, X_test, y_test 

    else:
        train_data = X.sample(frac=1-test_size, random_state=42)
        test_data = X.drop(train_data.index)

        X_train, y_train = make_X_y(train_data) 
        X_test, y_test = make_X_y(test_data) 

        return X_train, y_train, X_test, y_test 

def build_model(args, input_shape):
    
    return None  
    

def execute_exp(args):

    print('Test for wandb')

    # Load the data 
    rainy_days = load_data(args) 
    
    # Preprocess the data
    rainy_days = preprocess_data(rainy_days)
    
    # Drop the columns that are not needed for training 
    filtered_data = filter_data(rainy_days)
    
    # Split the data into training, validation and testing data 
    X_train,y_train,X_valid, y_valid, X_test, y_test = split_data(rainy_days,val_size=0.2, test_size=0.2)  
    print('Data has been split into training, validation and testing data with following shapes:')
    print(X_train.shape, y_train.shape, X_valid.shape, y_valid.shape, X_test.shape, y_test.shape)
    
    # Build model    
    # model = build_model(args, X_train.shape[1]) 
    
    return None     

if __name__ == "__main__":
    '''
    The Program execution starts here.
    '''
    # Create an argument parser to read the data from a file 
    args = create_parser()
    
    # In case the args are not set from file, it will retry to set args from the parser
    if args is None:
        args = create_parser()
    
    # Check the arguments 
    args = check_args(args) 
    
    # Initialize wandb 
    
    # Need to add more model parameters for a unique name  
    # run_name = f'{args.station}_{args.year}' 
    run_name = 'Setup Test'
    run = wandb.init(project='ZR', 
               entity='ai2es',
               name=run_name, 
               dir='/scratch/vishnupk/wandb', 
               config=args,
               job_type='ZR model',
               tags=['Setup Test', 'Data Loading']
               )
    
    execute_exp(args)
    
    
    print('Done!') 
    run.finish() 
    
# end main