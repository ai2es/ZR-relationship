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

def create_scatter_plot(actual, predicted): 
    '''
    This function will create a scatter plot of the actual vs the predicted values. 
    '''
    import matplotlib.pyplot as plt
    print('Creating Scatter Plot...')
    print(actual.shape, predicted.shape)
    if actual.shape[0] != predicted.shape[0]: 
        print('Actual and Predicted values do not have the same shape.')
        return None
    
    x = np.linspace(0, 8, 8)
    
    plt.figure(figsize=(10,10))
    plt.scatter(actual, predicted, alpha=0.5) 
    plt.plot(x, x, color='red', linestyle='--')
    
    # Setting our axes up by the same number
    plt.xlim(0,8)
    plt.ylim(0,8)
    
    plt.xlabel('Actual Rainfall Rate (mm/hr)') 
    plt.ylabel('Predicted Rainfall Rate (mm/hr)') 
    plt.title('Actual vs Predicted Rainfall Rate') 
    plt.grid(True) 
    plt.savefig('actual_vs_predicted.png') 
    wandb.log({'Scatter Plot': wandb.Image('actual_vs_predicted.png')}) 
    plt.show() 

    return None 

def create_temporal_plot(actual, predicted, test = True):
    '''
    
    This function will create a temporal plot of the predictions and the actual values. 
    
    actual: Actual values of the rainfall rate. 
    predicted: Predicted values of the rainfall rate. 
    
    Either one expected to be pandas series for datetime index.
    '''
    if not isinstance(actual, pd.Series) and not isinstance(predicted, pd.Series):
        print('Actual or Predicted values should be pandas series with datetime index for temporal plot.')
        return None
    
    if not isinstance(actual, pd.Series) or not isinstance(predicted, pd.Series): 
         
        if not isinstance(predicted, pd.Series): 
            print('Predicted values not in pandas series format. Converting to pandas series...')
            print('Assuming the index is the same as the actual values')
            predicted = pd.Series(predicted) 
            predicted.index = actual.index
        else:
            print('Actual values not in pandas series format. Converting to pandas series...')
            print('Assuming the index is the same as the predicted values')
            actual = pd.Series(actual) 
            actual.index = predicted.index
    
    # sort the values by the index 
    actual = actual.sort_index() 
    predicted = predicted.sort_index() 
    
    print('Creating Temporal Plot...')
    
    plt.figure(figsize=(10,5))
    
    plt.plot(actual, label='Actual', color='blue')
    plt.plot(predicted, label='Predicted', color='red')
    
    plt.xlabel('Time')
    plt.ylabel('Rainfall Rate (mm/hr)')
    
    plt.legend()
    plt.grid(True)
    if test:
        plt.title('Temporal Plot of Actual and Predicted Rainfall Rate for Test Data')
        plt.savefig('temporal_plot_test.png')
        wandb.log({'Temporal Plot for Test': wandb.Image('temporal_plot_test.png')})
    else:
        plt.title('Temporal Plot of Actual and Predicted Rainfall Rate')
        plt.savefig('temporal_plot.png')
        wandb.log({'Temporal Plot': wandb.Image('temporal_plot.png')})
    
    plt.show()
    
    return None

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
    model.compile(optimizer=opt, loss= rmse_weighted_loss, metrics=[keras.metrics.RootMeanSquaredError()]) 

    # Print the model summary
    model.summary() 

    return model 

def rmse_weighted_loss(y_true, y_pred):
    '''
    This function will define a custom loss function for the model. 
    '''
    import numpy as np 
    
    # Build the weights for the loss function 
    weights = tf.math.log(1.1 + y_true)

    # Calculate the squared difference 
    squared_difference = tf.square(y_true - y_pred) 
    
    # Calculate the weighted squared difference 
    weighted_squared_difference = squared_difference * weights 
    
    
    return tf.reduce_mean(weighted_squared_difference)

def compute_fvaf(y_true, y_pred):
    '''
    This function will compute the Fraction accounted for variance (FVAF) for the model. 
    '''
    mse = np.mean((y_pred - y_true)**2)
    var = np.mean((y_true - np.mean(y_true))**2)
    
    fvaf = 1 - (mse/var)
    
    return fvaf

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
        print(weights)
        weights = weights/weights.sum() # Equal weights for all examples 

    history = model.fit(X_train, y_train,
                        epochs=args.epochs,
                        verbose=0,
                        sample_weight=weights,  
                        # steps_per_epoch=100,
                        # batch_size=32,
                        validation_data=(X_valid, y_valid),
                        callbacks=[keras.callbacks.EarlyStopping(patience=30, restore_best_weights=True),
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
    # mp = Z_to_R(X_test.iloc[:,-1], 200, 1.6)
    # sdc = Z_to_R(X_test.iloc[:,-1], 300, 1.4) 
    
    train_predictions = model.predict(X_train)
    train_predictions = np.squeeze(train_predictions)
    
    test_predictions = model.predict(X_test)
    test_predictions = np.squeeze(test_predictions)

    # df = pd.DataFrame({'marshall_palmer': mp, 'summer_deep_convection': sdc, 'actual': y_test ,'model_output': test_predictions})  
    
    # create_rainfall_rate_plot(df.sample(100))
    # create_plotly_scatter_plots(df, args) 
    create_scatter_plot(y_test, test_predictions)
    create_temporal_plot(y_test, test_predictions, test=True)
    create_temporal_plot(y_train, train_predictions, test=False)
    # Fraction accounted for variance (FVAF)
    # FVAF = 1- (MSE/VAR)
    
    test_fvaf = compute_fvaf(y_test, test_predictions) 
    wandb.log({'Test FVAF': test_fvaf}) 
    
    
    train_fvaf = compute_fvaf(y_train, train_predictions)
    wandb.log({'Train FVAF': train_fvaf})
    
    
    
    # my_table = wandb.Table(dataframe=df)
    # wandb.log({'output_comparision': my_table})
    
    # mp_rmse = np.sqrt(np.mean((mp - y_test)**2)) 
    # sdc_rmse = np.sqrt(np.mean((sdc - y_test)**2)) 
    
    # wandb.log({'Marshall Palmer RMSE': mp_rmse, 'Summer Deep Convection RMSE': sdc_rmse}) 
    
    # print(f'Marshall Palmer RMSE: {mp_rmse}') 
    # print(f'Summer Deep Convection RMSE: {sdc_rmse}') 
    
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
    
    # print(device_lib.list_local_devices())
    
    physical_devices = tf.config.experimental.list_physical_devices('GPU') 
    if physical_devices:
        print('GPU Available') 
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