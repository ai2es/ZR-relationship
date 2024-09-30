import pandas as pd 
import numpy as np
import keras
import tensorflow as tf 
from tensorflow.python.client import device_lib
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
    parser.add_argument('--test_model', action='store_true', help='Set to True to test the model')
    parser.add_argument('--ZR_model', action='store_true', help='Set to True to use the ZR model')
    parser.add_argument('--weighted', action='store_true', help='Set to True to use weighted loss')
    parser.add_argument('--epochs', type=int, default=10000, help='Number of epochs for the model')

    # ZR model arguments 
    # parser.add_argument('--set_a', type=bool, default=False, help='Set A to be a constant for ZR model')
    # parser.add_argument('--set_b', type=bool, default=False, help='Set B to be a constant for ZR model') 
    parser.add_argument('--a', type=float, default=None, help='Value of A for ZR model')
    parser.add_argument('--b', type=float, default=None, help='Value of B for ZR model') 
    
    # Model Parameters 
    parser.add_argument('--lr', type=float, default=0.0001, help='Learning rate for the model')
    parser.add_argument('--lr_decay', type=float, default=0.01, help='Learning rate decay for the model')
    parser.add_argument('--clipnorm', type=float, default=1.0, help='Clipnorm for the model')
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

def build_name(args):
    '''
    Build a unique name for the experiment based on the arguments. 
    '''
    name = ''
    if args.test_model:
        name += 'Mesonet_1_' 
    
    if args.epochs < 100:
        name+= 'test_'
    
    name+= f'{args.station}_{args.year}'
    
    if not args.ZR_model:
        name+= '_NN' 
    else:
        if args.a:
            name+=f'_a_{args.a}'
        if args.b:
            name+=f'_b_{args.b}'
    
    if args.weighted:
        name+= '_weighted' 

    name+=f'_{args.activation}_{args.lr}_clip_{args.clipnorm}_decay_{args.lr_decay}'
    
    return name

def build_tags(args):
    '''
    Build tags for the experiment based on the arguments. 
    '''
    tags = []

    # Test Model with all mesonet inputs set to 1. 
    if args.test_model:
        tags.append('Test_Model')

    # ZR Model that includes the ZR formula else, it is a Neural Network model 
    if args.ZR_model:
        tags.append('ZR_Model')
    else:
        tags.append('NN_Model')

    # If setting constants for A and B add the tags 
    if args.a:
        tags.append('Constant_A')
    if args.b:
        tags.append('Constant_B')
    if args.weighted:
        tags.append('Weighted')
    
    return tags

def create_plotly_scatter_plots(df, args):
    
    data =[[x,y] for (x,y) in zip(df['actual'], df['model_output'])]
    table = wandb.Table(data=data, columns = ['Actual', 'Model Output'])
    wandb.log({'scatter_plot': wandb.plot.scatter(table, 'Actual', 'Model Output')})

    return None 

def preprocess_data(rainy_days):
    '''

    Preprocess the data by removing the rows with missing values and computing the composite reflectivity.
    Add positional encoding for time of year and time of day. Converting precip rate to mm/hr.  

    '''

    # replace all nan values with -999 
    rainy_days.fillna(-999, inplace=True)

    # Create an encoder for time of year and time of day
    rainy_days['time_in_year']= np.sin(rainy_days.index.dayofyear/365.25) 
    rainy_days['time_in_day'] = np.sin(rainy_days.index.hour/24 + rainy_days.index.minute/(24*60) + rainy_days.index.second/(24*60*60))

    # Compute the composite reflectivity
    rainy_days.loc[:,'max_reflectivity'] = rainy_days['reflectivity'].apply(lambda x: np.nanmax(x))
    
    # Compute the precip rate in mm/hr 
    rainy_days['precip_rate'] = rainy_days['precip_rate'] * 12 # Convert to mm/hr 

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

def filter_nn_data(rainy_days):
    '''
    Filter the data to remove the columns that are not needed for training. 
    '''
    x_features = rainy_days.columns
    
    # Drop the columns from the data. 
    x_features = x_features.drop(['station', 'lat', 'lon', 'precip',
                                  'precip_max_intensity', 'precip_total'])
     
    return rainy_days[x_features]

def make_X_y(df):
    '''
    Split the data into X and Y. 
    '''
    y = df['precip_rate'] 
    # y = normal_precip * 12 # Convert to mm/hr 
    X = df.drop(['precip_rate'], axis =1)
    
    # idx = np.argmax(y)
    # print(f'max reflectivity is {X.iloc[idx,-1]} and max precip rate is {normal_precip[idx]} x 12 = {y[idx]}')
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

def build_ZR_model(args, input_shape):
    
    # Define the model 
    
    
    # Input Layers  
    mesonet_data_inner = keras.Input(shape=(input_shape - 1,), name='mesonet_data inner')
    mesonet_data_outer = keras.Input(shape=(input_shape - 1,), name='mesonet_data outer') 
    radar_data = keras.Input(shape=(1,), name='radar_data')
    
    # Dense Layers 
    x = keras.layers.Dense(1000, activation=args.activation)(mesonet_data_inner)
    x = keras.layers.BatchNormalization()(x)  
    x = keras.layers.Dense(500, activation=args.activation)(x)
    x = keras.layers.BatchNormalization()(x) 
    x = keras.layers.Dense(250, activation=args.activation)(x) 
    x = keras.layers.BatchNormalization()(x) 
    x = keras.layers.Dense(8, activation=args.activation)(x) 
    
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
    
    # Learning rate scheduler 
    learning_rate_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
    initial_learning_rate=args.lr,
    decay_steps=1000,
    decay_rate=args.lr_decay,
    )
    
    # Compile the model 
    opt = keras.optimizers.Adam(learning_rate = learning_rate_schedule, clipnorm=args.clipnorm)
    # output_layers = [inner_a, inner_b, a2, b2, r] 
    model.compile(optimizer=opt, loss='mse', metrics=[keras.metrics.RootMeanSquaredError()]) 
    # model.metrics_names+=output_layers
    # model.metrics_tensors+=[layer.outputs for layer in output_layers ] 
    
    return inner_model, model
  
def build_test_model(args, input_shape):
    
    '''
    This is a function to build models with all mwsonet inputs as 1. 
    This function will help us created a ZR relationship only using the composite reflectivity. 
    
    Create the baseline model
    '''
    
    # Input Layers  
    mesonet_data_inner = keras.Input(shape=(input_shape - 1,), name='mesonet_data inner')
    mesonet_data_outer = keras.Input(shape=(input_shape - 1,), name='mesonet_data outer') 
    radar_data = keras.Input(shape=(1,), name='radar_data')
    
    # Set all the inputs to 1. 
    x =  keras.layers.Lambda(lambda x: (x*0) + 1, name='Set_in_to_1')(mesonet_data_inner)
    
    # Learnable parameters 
    x = keras.layers.Dense(32, activation=args.activation)(x) 
    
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
    
    # Define outer model 
    model = keras.Model(inputs=[mesonet_data_outer, radar_data], outputs=r, name='ZR_Model')
    
    # Learning rate scheduler 
    learning_rate_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
    initial_learning_rate=args.lr,
    decay_steps=1000,
    decay_rate=args.lr_decay,
    )
    
    # Compile the model 
    opt = keras.optimizers.Adam(learning_rate = learning_rate_schedule, clipnorm=args.clipnorm)
    # output_layers = [inner_a, inner_b, a2, b2, r] 
    model.compile(optimizer=opt, loss='mse', metrics=[keras.metrics.RootMeanSquaredError()]) 
    # model.metrics_names+=output_layers
    # model.metrics_tensors+=[layer.outputs for layer in output_layers ] 
    
    return inner_model, model

def create_rainfall_rate_plot(sampled_df):
    # sort sampled_df by actual values
    sampled_df = sampled_df.sort_values(by='actual') 
    x_axis = np.linspace(0, len(sampled_df), len(sampled_df))
    plt.figure(figsize=(10,5))
    plt.title('Rainfall Rate Comparison') 
    plt.scatter(x_axis, sampled_df['marshall_palmer'], c='g', label='Marshall Palmer', alpha=0.5, s = 5, marker='+')
    plt.scatter(x_axis, sampled_df['summer_deep_convection'], c='b', label='Summer Deep Convection', alpha=0.5, s=5, marker='+') 
    plt.scatter(x_axis, sampled_df['actual'], c='r', label='Actual', s =10, marker='o') 
    plt.scatter(x_axis, sampled_df['model_output'], c='purple', label='Model Output', alpha=0.5, s = 7, marker='x')
    plt.xlabel('Samples')
    plt.ylabel('Rainfall Rate (mm/hr)')
    plt.legend()
    wandb.log({"Rainfall Rate Comparision": wandb.Image(plt)})

    return None 
    
def  Z_to_R(radar_data_input, a, b):
    return (10 ** (radar_data_input/10) / a) ** (1/b)

def build_weighted_examples(y):
    '''
    This function will build the weighted examples for the model.
    The aim is to create a high weight for the examples where the rainfall rate is high and low weight for the examples where the rainfall rate is low. 

    We will be using a set rainfall rate as a max to assign these weights. As the max rainfall rate in the dataset is 100 mm/hr, we will use this as the max. 

    '''

    max_rainfall = 70.0 
    weights = np.zeros(y.shape) 

    weights = np.log(1 + y) / np.log(1 + max_rainfall)
    
    # weights = 1 - ((max_rainfall - y)/max_rainfall)

    # In rare case (think flooding) where the rainfall rate is more than 100 mm/hr, we will assign a weight of 1.0 
    # weights[y > max_rainfall] = 1.0 

    return weights 

def create_ZR_plot(a,b):
    
    Z = np.linspace(0, 25, 100) 
    model_out = Z_to_R(Z, a, b) 
    mp = Z_to_R(Z, 200, 1.6) 
    sdc = Z_to_R(Z, 300, 1.4) 
    plt.figure(figsize=(10,5))
    plt.title('ZR Relationship') 
    plt.plot(Z, model_out, c='purple', label='Model Output') 
    plt.plot(Z, mp, c='g', label='Marshall Palmer') 
    plt.plot(Z, sdc, c='b', label='Summer Deep Convection') 
    plt.xlabel('Reflectivity (dBZ)') 
    plt.ylabel('Rainfall Rate (mm/hr)') 
    plt.legend() 
    wandb.log({"ZR Relationship": wandb.Image(plt)}) 
    return None 

def build_model(args, input_shape):
    
    # Input Layers  
    mesonet_data_inner = keras.Input(shape=(input_shape - 1,), name='mesonet_data inner')
    mesonet_data_outer = keras.Input(shape=(input_shape - 1,), name='mesonet_data outer') 
    radar_data = keras.Input(shape=(1,), name='radar_data')
    
    # Dense Layers 
    x = keras.layers.Dense(1000, activation=args.activation)(mesonet_data_inner)
    # x = keras.layers.BatchNormalization()(x)  
    # x = keras.layers.Dense(500, activation=args.activation)(x)
    # x = keras.layers.BatchNormalization()(x) 
    # x = keras.layers.Dense(250, activation=args.activation)(x) 
    # x = keras.layers.BatchNormalization()(x) 
    # x = keras.layers.Dense(8, activation=args.activation)(x) 
    
    #output layers for inner model 
    inner_a = keras.layers.Dense(1, activation=args.a_activation, name='parameter_A')(x)
    inner_b = keras.layers.Dense(1, activation=args.b_activation, name='parameter_B')(x) 
    
    # Adjustment to inner layer to perform elu + 1 
    inner_a = inner_a + 1 
    inner_b = inner_b + 1 
    
    # Dense Layers for outer model 
    
    inner_model = keras.Model(inputs=mesonet_data_inner, outputs=[inner_a,inner_b], name = 'Inner_Model')

    # Define Outer model 
    
    # Get outputs from inner model 
    a2, b2 = inner_model(mesonet_data_outer) 
    
    # Concatenate these outputs with the radar data 
    merged = keras.layers.Concatenate(axis=1)([radar_data, a2, b2])
    
    # pass them through the dense 
    x_outer = keras.layers.Dense(1000, activation=args.activation)(merged)
    x_outer = keras.layers.BatchNormalization()(x_outer) 
    x_outer = keras.layers.Dense(500, activation=args.activation)(x_outer) 
    x_outer = keras.layers.BatchNormalization()(x_outer) 
    x_outer = keras.layers.Dense(250, activation=args.activation)(x_outer) 
    
    r = keras.layers.Dense(1, activation=args.activation, name='precip_rate')(x_outer)
    
    model = keras.Model(inputs=[mesonet_data_outer, radar_data], outputs=r, name='Rainfall_Model') 
    
    # Learning rate scheduler 
    learning_rate_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
    initial_learning_rate=args.lr,
    decay_steps=1000,
    decay_rate=args.lr_decay,
    )
    
    # Compile the model 
    opt = keras.optimizers.Adam(learning_rate = learning_rate_schedule, clipnorm=args.clipnorm)
    # output_layers = [inner_a, inner_b, a2, b2, r] 
    model.compile(optimizer=opt, loss='mse', metrics=[keras.metrics.RootMeanSquaredError()]) 
    # model.metrics_names+=output_layers
    # model.metrics_tensors+=[layer.outputs for layer in output_layers ] 
    
    return inner_model, model 

def execute_ZR(args):

    # print('Test for saving parameter a and b into wandb')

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
 
    if args.test_model:
        print('Building a test model with all mesonet inputs set to 1.')
        print('...')
        inner_model, model = build_test_model(args, X_train.shape[1])
        
    else: 
        inner_model, model = build_ZR_model(args, X_train.shape[1])
    

        
    # Plot model 
    print(model.summary())
    keras.utils.plot_model(model,to_file='model_plot.png', show_shapes=True, show_layer_names=True, expand_nested=False) 
    keras.utils.plot_model(inner_model,to_file='inner_model_plot.png', show_shapes=True, show_layer_names=True, expand_nested=False)
    
    # Log the models to Wandb 
    wandb.log({'model_graph': wandb.Image('model_plot.png')})
    wandb.log({'inner_model_graph': wandb.Image('inner_model_plot.png')})
    
    # train the model 
    history = model.fit([X_train.iloc[:,:-1], X_train.iloc[:,-1]], y_train,
                        epochs=10000,
                        verbose=0,
                        # steps_per_epoch=100,
                        # batch_size=32,
                        validation_data=([X_valid.iloc[:,:-1], X_valid.iloc[:,-1]], y_valid),
                        callbacks=[keras.callbacks.EarlyStopping(patience=200, restore_best_weights=True),
                                   wandb.keras.WandbMetricsLogger(),
                                   #wandb.keras.WandbCallback(monitor='val_loss', mode='min', save_model=True)
                                   ])     
    
    # get a and b 
    a,b = inner_model.predict(X_test.iloc[:,:-1])
    print(f'a: {np.mean(a)} , b: {np.mean(b)}')

    wandb.log({'a': np.mean(a), 'b': np.mean(b)})
    
    
    print('Data has been evaluated')
    
    train_eval = model.evaluate([X_train.iloc[:,:-1], X_train.iloc[:,-1]], y_train) 
    val_eval = model.evaluate([X_valid.iloc[:,:-1], X_valid.iloc[:,-1]], y_valid) 
    test_eval = model.evaluate([X_test.iloc[:,:-1], X_test.iloc[:,-1]], y_test) 
    
    wandb.log({'Train RMSE': train_eval[1], 'Val RMSE': val_eval[1], 'Test RMSE': test_eval[1]})
    
    print('Training Evaluation')
    print(train_eval)
    
    print('Validation Evaluation')
    print(val_eval)
    
    print('Test Evaluation') 
    print(test_eval)
    
    # plot the a,b values against the marshall palmer and summer deep convection model 
    
    # Create Marshall palmer and summer deep convection model outputs 
    mp = Z_to_R(X_test.iloc[:,-1], 200, 1.6)
    sdc = Z_to_R(X_test.iloc[:,-1], 300, 1.4) 
    test_ab = model.predict([X_test.iloc[:,:-1], X_test.iloc[:,-1]])
    
    df = pd.DataFrame({'marshall_palmer': mp, 'summer_deep_convection': sdc, 'actual': y_test ,'model_output': test_ab})  
    
    create_rainfall_rate_plot(df.sample(100, random_state=42)) 
    
    create_ZR_plot(np.mean(a), np.mean(b))
    
    mp_rmse = np.sqrt(np.mean((mp - y_test)**2)) 
    sdc_rmse = np.sqrt(np.mean((sdc - y_test)**2)) 
    
    wandb.log({'Marshall Palmer RMSE': mp_rmse, 'Summer Deep Convection RMSE': sdc_rmse}) 
    
    print(f'Marshall Palmer RMSE: {mp_rmse}') 
    print(f'Summer Deep Convection RMSE: {sdc_rmse}') 
    
    return None     

def build_nn_model(args, input_shape):
        
        # Input Layers  
        input_layer = keras.Input(shape=(input_shape,), name='input_layer')

        # Dense Layers
        x = keras.layers.Dense(32, activation=args.activation)(input_layer)
        x = keras.layers.BatchNormalization()(x)
        x = keras.layers.Dense(16, activation=args.activation)(x)
        x = keras.layers.BatchNormalization()(x)
        x = keras.layers.Dense(8, activation=args.activation)(x) 

        # Output Layer 
        r = keras.layers.Dense(1, activation=args.activation, name='precip_rate')(x)
        r = r+1 # Add 1 to the output to make it positive (elu + 1) 

        
        model = keras.Model(inputs=input_layer, outputs=r, name='Rainfall_Model') 
        
        # Learning rate

        learning_rate_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
                                                    initial_learning_rate=args.lr,
                                                    decay_steps=1000,
                                                    decay_rate=args.lr_decay,
                                                    )
        
        # Compile the model 
        opt = keras.optimizers.Adam(learning_rate = learning_rate_schedule, clipnorm=args.clipnorm) 
        
        model.compile(optimizer=opt, loss= 'mse', metrics=[keras.metrics.RootMeanSquaredError()]) 

        return model 

def execute_nn(args):
    '''
    Execute the experiment for the given arguments.
    '''
    
    # Load the data
    rainy_days = load_data(args)

    # Preprocess the data
    rainy_days = preprocess_data(rainy_days)

    # Drop the columns that are not needed for training
    filtered_data = filter_data(rainy_days)

    # Split the data into training, validation and testing data
    X_train, y_train, X_valid, y_valid, X_test, y_test = split_data(filtered_data, val_size=0.2, test_size=0.2)

    print('Data has been split into training, validation and testing data with following shapes:')

    print(X_train.shape, y_train.shape, X_valid.shape, y_valid.shape, X_test.shape, y_test.shape)

    # Build model

    model = build_nn_model(args, X_train.shape[1])

    # Plot model

    print(model.summary())

    keras.utils.plot_model(model, to_file='model_plot.png', show_shapes=True, show_layer_names=True, expand_nested=False)

    # Log the models to Wandb

    wandb.log({'model_graph': wandb.Image('model_plot.png')})

    # train the model

    history = model.fit(X_train, y_train,
                        epochs=10000,
                        verbose=0,
                        # steps_per_epoch=100,
                        # batch_size=32,
                        validation_data=(X_valid, y_valid),
                        callbacks=[keras.callbacks.EarlyStopping(patience=50, restore_best_weights=True),
                                   wandb.keras.WandbMetricsLogger(),
                                   # wandb.keras.WandbCallback(monitor='val_loss', mode='min', save_model=True)
                                   ])

    print('Data has been evaluated')

    train_eval = model.evaluate(X_train, y_train)
    val_eval = model.evaluate(X_valid, y_valid)
    test_eval = model.evaluate(X_test, y_test)

    wandb.log({'Train RMSE': train_eval[1], 'Val RMSE': val_eval[1], 'Test RMSE': test_eval[1]})
    
    print('Training Evaluation')
    print(train_eval)

    print('Validation Evaluation')
    print(val_eval)

    print('Test Evaluation')
    print(test_eval)

    # plot the a,b values against the marshall palmer and summer deep convection model 
    
    # Create Marshall palmer and summer deep convection model outputs 
    mp = Z_to_R(X_test.iloc[:,-1], 200, 1.6)
    sdc = Z_to_R(X_test.iloc[:,-1], 300, 1.4) 
    test_ab = model.predict(X_test)
    test_ab = np.squeeze(test_ab)
    print(test_ab.shape)

    df = pd.DataFrame({'marshall_palmer': mp, 'summer_deep_convection': sdc, 'actual': y_test ,'model_output': test_ab})  
    
    create_rainfall_rate_plot(df.sample(100, random_state=42)) 
    
    mp_rmse = np.sqrt(np.mean((mp - y_test)**2)) 
    sdc_rmse = np.sqrt(np.mean((sdc - y_test)**2)) 
    
    wandb.log({'Marshall Palmer RMSE': mp_rmse, 'Summer Deep Convection RMSE': sdc_rmse}) 
    
    print(f'Marshall Palmer RMSE: {mp_rmse}') 
    print(f'Summer Deep Convection RMSE: {sdc_rmse}') 
    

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
    
    # Experiment Name build 
    
    
    # Initialize wandb 
    
    # Need to add more model parameters for a unique name  
    # run_name = f'{args.station}_{args.year}' 
    run_name = build_name(args)
    tag_list = build_tags(args)
    
    run = wandb.init(project='ZR', 
               entity='ai2es',
               name=run_name, 
               dir='/scratch/vishnupk/wandb', 
               config=args,
               job_type='ZR model',
               tags=tag_list
               )
    
    # use GPU if available 
    
    print(device_lib.list_local_devices())
    
    physical_devices = tf.config.experimental.list_physical_devices('GPU') 
    if physical_devices:
        print('GPU Available:', tf.config.list_physical_devices('GPU')) 
        tf.config.experimental.set_memory_growth(physical_devices[0], True) 
    else:
        print('No GPU Available...') 
        
    # Execute the experiment
    
    if not args.nogo:

        if args.ZR_model:
            print('Executing ZR Model')
            execute_ZR(args)
        else:
            print('Executing Neural Network Model')
            execute_nn(args)
        
        print('Done!') 
        
    run.finish() 
    
# end main