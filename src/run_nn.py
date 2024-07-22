import pandas as pd 
import numpy as np 
import os 
import sys 
import argparse 
import tensorflow as tf 
import keras 
from tensorflow.python.client import device_lib
import wandb
import matplotlib.pyplot as plt 
from run_model import create_parser, check_args, build_name, build_tags, load_data, split_data, Z_to_R, create_rainfall_rate_plot, create_plotly_scatter_plots
from run_model import build_weighted_examples
import tensorflow as tf
import plotly.express as px 

def nn_preprocess_data(data):
    '''
    This function will preprocess the data by padding the reflectivity values to make them of the same length.
    1. Convert all the reflectivity values to numpy arrays. 
    2. Pad the reflectivity values with -999 to make them of the same length. 
    3. Create a new dataframe with the padded reflectivity values. 
    4. Drop the original reflectivity column from the data. 
    5. Fill the NaN values with -999. 
    6. Return the preprocessed data. 
    
    '''
    max_len = 24 
    refl = data['reflectivity'].values
    for i in range(len(refl)):
        refl[i] = np.pad(refl[i], (0, 24-len(refl[i])), 'constant', constant_values=(-999))
     
    refl = np.array(refl) 
    refl = np.vstack(refl)
    
    cols = ['refl_'+str(i+1) for i in range(24)]
    
    df = pd.DataFrame(refl, columns=cols) 
    df.index = data.index 
    df['max_reflectivity'] = data['reflectivity'].apply(lambda x: max(x))
    data = pd.concat([data, df], axis=1) 
    data.drop('reflectivity', axis=1, inplace=True) 
    data.fillna(-999, inplace=True)
    return data 

def nn_filter_data(data): 

    '''
    This function will filter the data by removing unwanted columns. 
    '''
    # Drop the columns that are not needed for training
    
    x_features = data.columns
    
    # Drop the columns from the data. 
    x_features = x_features.drop(['station', 'lat', 'lon', 'precip',
                                  'precip_max_intensity', 'precip_total'])
     
    return data[x_features]

def extract_reflectivity(data): 
    '''
    This function will separate the reflectivity column from the data. 
    '''
    # Get the reflectivity column from the data and convert it to a numpy array 
    refl = np.array(data['reflectivity'])

    # Get the maximum length of the reflectivity values 
    max_length = max([len(x) for x in refl]) 
    print('Max Length:', max_length)
    # Pad the reflectivity values with -999 to make them of the same length 
    for i in range(len(refl)):
        x = np.array(refl[i]).astype('float32')
        x[np.isnan(x)] = -999
        x = np.pad(x, (0, max_length - len(x)), constant_values=-999)
        refl[i] = x

    data.drop('reflectivity', axis=1, inplace=True)

    return refl, data

def build_model(args, input_shape):
    '''
     This function will build a NN model using the given arguments.   
    '''
    # Define the input layers
    input = keras.layers.Input(shape=(input_shape,), name='input')

    # Define the hidden layers 
    x = keras.layers.Dense(64, activation=args.activation, name='hidden1')(input) 
    x = keras.layers.BatchNormalization()(x)    
    x = keras.layers.Dense(32, activation=args.activation, name='hidden2')(x) 
    x = keras.layers.BatchNormalization()(x) 
    x = keras.layers.Dense(8, activation=args.activation, name='hidden3')(x) 


    # Define the output layer 
    x = keras.layers.Dense(1, activation=args.activation, name='output')(x)
    r = x + 1
    
    model = keras.models.Model(inputs= input, outputs=r)

    # Learning rate scheduler 
    learning_rate_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
    initial_learning_rate=args.lr,
    decay_steps=1000,
    decay_rate=args.lr_decay,
    )
    
    # Compile the model 
    opt = keras.optimizers.Adam(learning_rate = learning_rate_schedule, clipnorm=args.clipnorm)
    model.compile(optimizer=opt, loss='mse', metrics=[keras.metrics.RootMeanSquaredError()]) 

    # Print the model summary
    model.summary() 

    return model 

def execute_nn(args): 

    '''

    This function will execute the Neural Network model for the given arguments.
    
    '''

    # Load the data 
    data = load_data(args)
    data = nn_preprocess_data(data)

    # filter the data by removing unwanted columns 
    # Drop the columns that are not needed for training 
    filtered_data = nn_filter_data(data)
    
    # Split the data into training, validation and testing data 
    X_train,y_train,X_valid, y_valid, X_test, y_test = split_data(filtered_data,val_size=0.2, test_size=0.2)  
    print('Data has been split into training, validation and testing data with following shapes:')
    print(X_train.shape, y_train.shape, X_valid.shape, y_valid.shape, X_test.shape, y_test.shape)


    # Create a Neural Network model 
    model = build_model(args, X_train.shape[1])


    # Plot model 
    # print(model.summary())
    keras.utils.plot_model(model,to_file='model_plot.png', show_shapes=True, show_layer_names=True, expand_nested=False) 
    # keras.utils.plot_model(inner_model,to_file='inner_model_plot.png', show_shapes=True, show_layer_names=True, expand_nested=False)
    
    # Log the models to Wandb 
    wandb.log({'model_graph': wandb.Image('model_plot.png')})
    # wandb.log({'inner_model_graph': wandb.Image('inner_model_plot.png')})
    if args.weighted:
        print('\n')
        print('Running with weighted examples...')

        weights = build_weighted_examples(y_train) 
    
    else: 
        weights = np.ones(y_train.shape[0])
        weights = weights/weights.sum() # Equal weights for all examples 

    history = model.fit(X_train, y_train,
                        epochs=10000,
                        verbose=0,
                        sample_weight=weights,  
                        # steps_per_epoch=100,
                        # batch_size=32,
                        validation_data=(X_valid, y_valid),
                        callbacks=[keras.callbacks.EarlyStopping(patience=200, restore_best_weights=True),
                                   wandb.keras.WandbMetricsLogger(),
                                   wandb.keras.WandbModelCheckpoint(filepath='/scratch/vishnupk/wandb/models/nn_model_{epoch:02d}_{val_loss:.2f}.keras',
                                                                    monitor='val_loss', verbose=0, mode='min', save_best_only=False)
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
    
    create_rainfall_rate_plot(df.sample(100))
    create_plotly_scatter_plots(df, args) 
    
    # my_table = wandb.Table(dataframe=df)
    # wandb.log({'output_comparision': my_table})
    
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
    
    # print(device_lib.list_local_devices())
    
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

        print('Executing Neural Network Model')
        execute_nn(args)
        
        print('Done!') 
        
    run.finish() 
    
# end main