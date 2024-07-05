import pandas as pd 
import numpy as np
import keras
import tensorflow as tf 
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
    
    # Experiment Parameters
    parser.add_argument('--nogo', action='store_true', help='Set to True to skip the experiment')
    
    # ZR model arguments 
    # parser.add_argument('--set_a', type=bool, default=False, help='Set A to be a constant for ZR model')
    # parser.add_argument('--set_b', type=bool, default=False, help='Set B to be a constant for ZR model') 
    parser.add_argument('--a', type=float, default=None, help='Value of A for ZR model')
    parser.add_argument('--b', type=float, default=None, help='Value of B for ZR model') 
    
    # Model Parameters 
    parser.add_argument('--lr', type=float, default=0.0001, help='Learning rate for the model')
    parser.add_argument('--lr_decay', type=float, default=0.01, help='Learning rate decay for the model')
    parser.add_argument('--activation', type=str, default='elu', help='Activation function for the intermediate steps of the model')
    parser.add_argument('--a_activation', type=str, default='elu', help='Activation function for the output layer of the model')
    parser.add_argument('--b_activation', type=str, default='sigmoid', help='Activation function for the output layer of the model')
    
    return parser.parse_args()

def check_args(args):
    
    # Station should always be in upper case.  
    args.station = args.station.upper() 
    
    # Check if the year is valid 
    if args.year < 1900 or args.year > 2025:
        raise ValueError('Year should be between 1900 and 2025') 
    
    # Check if set_a or set_b is set 
    if args.a and args.b:
        raise ValueError('Both set_a and set_b cannot be set, This will result in No trainable parameters!') 
    
    # # Check if a_value and b_value are set 
    # if args.set_a and args.a_value is None:
    #     raise ValueError('If set_a is set, a_value should also be set') 
    
    # if args.set_b and args.b_value is None:
    #     raise ValueError('If set_b is set, b_value should also be set') 
    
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

def adapt_learning_rate(args, epoch):
    return (1/(1 + args.lr_decay * epoch)) * args.lr 

def build_model(args, input_shape):
    
    # Define the model 
    
    
    # Input Layers  
    mesonet_data_inner = keras.Input(shape=(input_shape - 1,), name='mesonet_data inner')
    mesonet_data_outer = keras.Input(shape=(input_shape - 1,), name='mesonet_data outer') 
    radar_data = keras.Input(shape=(1,), name='radar_data')
    
    # Dense Layers 
    x = keras.layers.Dense(64, activation=args.activation)(mesonet_data_inner)
    x = keras.layers.BatchNormalization()(x)  
    x = keras.layers.Dense(32, activation=args.activation)(x)
    x = keras.layers.BatchNormalization()(x) 
    x = keras.layers.Dense(16, activation=args.activation)(x) 
    x = keras.layers.BatchNormalization()(x) 
    
    # output layers for inner model 
    inner_a = keras.layers.Dense(1, activation=args.a_activation, name='parameter_A')(x)
    inner_b = keras.layers.Dense(1, activation=args.b_activation, name='parameter_B')(x) 
    
    # Adjustment to inner layer 
    
    if args.a_activation == 'elu':
        inner_a = inner_a + 1   # Perform elu + 1 
    
    elif args.a_activation == 'sigmoid': 
        inner_a = inner_a * 1000  # Perform sigmoid * 1000 
    
    if args.b_activation == 'elu' or args.b_activation == 'sigmoid': 
        inner_b = inner_b + 1  # Perform elu + 1 
    
    
    # Edit the model for setting A and B as constants 
    if args.a is not None:
        inner_a = keras.layers.Lambda(lambda x: (x*0) + args.a, output_shape=(1,), name='Constant_A')(inner_a) 
    if args.b is not None:   
        inner_b = keras.layers.Lambda(lambda x: (x*0) + args.b, output_shape=(1,), name='Constant_B')(inner_b)  
     
    
    inner_model = keras.Model(inputs=mesonet_data_inner, outputs=[inner_a,inner_b], name = 'Inner_Model')
    
    # Define Outer model 
    a2, b2 = inner_model(mesonet_data_outer) 
    
    # Compute the ZR relationship using the formula
    
    Z_mm = keras.layers.Lambda(lambda x: tf.math.pow(10.0, x/10.0),output_shape=(1,), name='Z_mm')(radar_data)
    Z_mm = keras.layers.Lambda(lambda x: tf.math.divide_no_nan(x[0], x[1]),output_shape=(1,), name='Z_over_a')((Z_mm, a2))
    r = keras.layers.Lambda(lambda x: tf.math.pow(x[0], 1/x[1]), output_shape=(1,), name='precip_rate')((Z_mm, b2)) 
    
    # Z_mm = tf.math.pow(10, radar_data/10)
    # Z_mm = tf.math.divide_no_nan(Z_mm, a2) 
    # r = tf.math.pow(Z_mm, 1/b2)
    
    # Define outer model 
    model = keras.Model(inputs=[mesonet_data_outer, radar_data], outputs=r, name='ZR_Model')
    
    
    # Compile the model 
    opt = keras.optimizers.Adam()
    # output_layers = [inner_a, inner_b, a2, b2, r] 
    model.compile(optimizer=opt, loss='mse', metrics=[keras.metrics.RootMeanSquaredError()]) 
    # model.metrics_names+=output_layers
    # model.metrics_tensors+=[layer.outputs for layer in output_layers ] 
    
    return inner_model, model
  
def execute_exp(args):

    print('Test for saving parameter a and b into wandb')

    # Load the data 
    rainy_days = load_data(args) 
    
    # Preprocess the data
    rainy_days = preprocess_data(rainy_days)
    
    # Drop the columns that are not needed for training 
    filtered_data = filter_data(rainy_days)
    
    # Split the data into training, validation and testing data 
    X_train,y_train,X_valid, y_valid, X_test, y_test = split_data(filtered_data,val_size=0.2, test_size=0.2)  
    print('Data has been split into training, validation and testing data with following shapes:')
    print(X_train.shape, y_train.shape, X_valid.shape, y_valid.shape, X_test.shape, y_test.shape)
    
    # Build model    
    inner_model, model = build_model(args, X_train.shape[1])
    
    # Plot model 
    print(model.summary())
    keras.utils.plot_model(model,to_file='model_plot.png', show_shapes=True, show_layer_names=True, expand_nested=False) 
    wandb.log({'model_graph': wandb.Image('model_plot.png')})
    
    my_lr_scheduler = keras.callbacks.LearningRateScheduler(adapt_learning_rate)
    
    # train the model 
    history = model.fit([X_train.iloc[:,:-1], X_train.iloc[:,-1]], y_train,
                        epochs=1000,
                        verbose=0,
                        # steps_per_epoch=100,
                        # batch_size=32,
                        validation_data=([X_valid.iloc[:,:-1], X_valid.iloc[:,-1]], y_valid),
                        callbacks=[keras.callbacks.EarlyStopping(patience=50, restore_best_weights=True),
                                   wandb.keras.WandbMetricsLogger(),
                                   my_lr_scheduler, 
                                   #wandb.keras.WandbCallback(monitor='val_loss', mode='min', save_model=True)
                                   ])     
    # Evaluate the model 
    model.evaluate([X_test.iloc[:,:-1], X_test.iloc[:,-1]], y_test) 
    
    # get a and b 
    a,b = inner_model.predict(X_test.iloc[:,:-1])
    print(np.mean(a),np.mean(b))
    wandb.log({'a': a, 'b': b})
    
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
               tags=['Setup Test', 'Model']
               )
    
    # use GPU if available 
    
    physical_devices = tf.config.experimental.list_physical_devices('GPU') 
    if physical_devices:
        print('GPU Available:', tf.config.list_physical_devices('GPU')) 
        tf.config.experimental.set_memory_growth(physical_devices[0], True) 
    else:
        print('No GPU Available...') 
        
    # Execute the experiment
    
    if not args.nogo: 
        execute_exp(args)
        print('Done!') 
        
    run.finish() 
    
# end main