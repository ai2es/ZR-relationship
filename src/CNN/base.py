#### IMPORTS ####

import stat
import time
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
import os 
import tensorflow as tf 
import keras 
import argparse
from tensorflow.python.client import device_lib
import xarray as xr
import wandb

### COMMAND LINE ARGUMENTS AND WANBD SETUP ###  
def create_parser():
    '''
    This function will help create the parser for the command line arguments. 
    '''
    parser = argparse.ArgumentParser(description='Run a Model.', fromfile_prefix_chars='@')
    
    # Basic Arguments for what to run in the model. 
    
    parser.add_argument('--year', type=str, default = '2016', help='Year to run the model for.')
    
    ## Mesonet Arguments 
    parser.add_argument('--station', type=str, help='Station Name', required=False)
    parser.add_argument('--mesonet_base_path', type=str,default='/home/vishnupk/ai2es/vishnupk/mesonet/', help='Path to the mesonet data.')
    
    ## Radiometer Arguments 
    parser.add_argument('--radiometer', action='store_true', help='Use radiometer data.')
    parser.add_argument('--radiometer_base_path', type=str, help='Path to the radiometer data.')
    
    ## Radar Arguments 
    parser.add_argument('--MDradar', action='store_true', help='Use 2D radar data.') 
    
    # Experiment Arguments 
    parser.add_argument('--nogo', action='store_true', help='Do not run the model.')
    parser.add_argument('--epochs', type=int, default=10000, help='Number of epochs to run the model for.')
    parser.add_argument('--steps_per_epoch', type=int, default=100, help='Number of steps per epoch.')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate for the model.')
    parser.add_argument('--lr_decay', type=float, default=0.95, help='Learning rate decay for the model.')
    parser.add_argument('--clipnorm', type=float, default=0.001, help='Clipnorm for the model.')
    parser.add_argument('--patience', type=int, default=100, help='Patience for the model.')
    
    return parser.parse_args()

def check_args(args):
    '''
    This function will check the arguments and make sure they are correct. 
    '''
    # TODO: Add more checks for the arguments.
    
    if args is None:
        args = create_parser() 
    
    return args

def build_run_name(args):
    '''
    This function will build the run name for the model. 
    '''
    
    name = args.station
    
    if args.epochs<100:
        name += '_test'

    if args.radiometer:
        name += '_radiometer'
    
    if args.clipnorm != 0.001:
        name += '_clipnorm_' + str(args.clipnorm)
    
    if args.lr != 0.001:
        name += '_lr_' + str(args.lr)
    
    if args.MDradar:
        name += '_2Dradar'

    return name

def build_run_tags(args):
    '''
    This function will build the run tags for the wandb setup. 
    '''
    tags = [args.station] 
    if args.radiometer:
        tags.append('radiometer')
    
    if args.epochs<100:
        tags.append('test')
    
    return tags 

#### IMPORT DATA FUNCTIONS #### 

def load_data(args):
    '''
    This function will load the data for the experiment. 
    '''
    # Radiometer stations list
    
    radiometer_stations = ['ALBA', 'BELL', 'BRON', 'BUFF', 'CHAZ', 'CLYM', 
                           'EHAM', 'JORD', 'OWEG', 'QUEE','REDH', 'STAT', 
                           'STON', 'SUFF', 'TUPP','WANT', 'WEBS']
    
    # # Load the mesonet data and get radar data for it 
    # print('Loading the mesonet data...') 
    
    # m_files = []
    
    # for path, subdirs, files in os.walk(args.mesonet_base_path):
    #     for name in files:
    #         if name.endswith('.nc'):
    #             m_files.append(os.path.join(path, name))
     
    # m_files = sorted(m_files)
    # # # Load all the mesonet station data 
    # # mesonet_data = xr.open_mfdataset(m_files).sel(station=args.station)
    
    # # Load the mesonet data 
   
    
    # df = pd.read_pickle('/home/vishnupk/ai2es/vishnupk/dataset/'+ args.station + '_2021.pkl')

    # if args.radiometer:
    #     if args.station in radiometer_stations:
    #         print('The station is in the radiometer data...') 
            
    #         radiometer_data = pd.read_pickle(args.radiometer_base_path + '/' + args.station + '_2021.pkl')
    
    # TEMPORARY: Load the mesonet data and radiometer data for BRON station.
    # Since we have radar data for this one station only for now.  
    if args.MDradar:
        mesonet_data = xr.open_dataset('/home/vishnupk/ai2es/vishnupk/mesonet/radar/2021/radar_BRON.nc')
        mesonet_data = mesonet_data.to_dataframe()  

        #compute the precipitation rate 
        mesonet_data['precip_rate'] = mesonet_data['precip'].diff()
        mesonet_data['precip_rate'] = mesonet_data['precip_rate']*12    # convert precip to mm/hr from mm/5min 
        mesonet_data['precip_rate'] = mesonet_data.apply(lambda x: x['precip'] if x['precip_rate']<0 else x['precip_rate'], axis=1) 
    
    else:
        mesonet_data = pd.read_pickle('/home/vishnupk/ai2es/vishnupk/dataset/BRON_2021.pkl')
    
    radiometer_data = xr.open_dataset('/home/vishnupk/ai2es/vishnupk/mesonet/radiometer/radiometer2021.nc')
        
    # Remove all non-preciptation examples
    mesonet_data = mesonet_data[mesonet_data['precip_rate'] > 0] 
    
    # get radiometer data for the station 
    radiometer_data = radiometer_data.sel(station='PROF_BRON')
    liquid = radiometer_data.liquid
    
    # add additional column for keeping track of time of day and time of year 
    mesonet_data['date'] = mesonet_data.index
    mesonet_data['liquid'] = mesonet_data['date'].apply(lambda x: liquid.sel(time=x, method='nearest').data)
    mesonet_data['cos_time_of_day'] = mesonet_data['date'].apply(lambda x: np.cos((x.hour + x.minute/60)/24))
    mesonet_data['cos_time_of_year'] = mesonet_data['date'].apply(lambda x: np.cos(x.dayofyear/365)) 
    mesonet_data['sin_time_of_day'] = mesonet_data['date'].apply(lambda x: np.sin((x.hour + x.minute/60)/24))
    mesonet_data['sin_time_of_year'] = mesonet_data['date'].apply(lambda x: np.sin(x.dayofyear/365)) 
    
    return mesonet_data 

def filter_data(data, args):
    '''
    This function will filter the data for the experiment. 
    '''
    # Filter the data 
    
    
    print(data)
    data = data.interpolate(method='linear', axis=0)
    
    meso_features = ['elev', 'tair', 'ta9m', 'tslo', 'relh', 'srad', 
                'pres', 'wspd_sonic', 'wmax_sonic', 'wssd_sonic', 'wdir_sonic',
                'wdsd_sonic', 'wspd_prop', 'wmax_prop', 'wssd_prop', 'wdir_prop',
                'wdsd_prop', 'wspd_merge', 'wmax_merge', 'wssd_merge', 'wdir_merge',
                'wdsd_merge', 'snow_depth', 'sin_time_of_day','cos_time_of_day', 'sin_time_of_year', 'cos_time_of_year']
    
    y_features = ['precip_rate']
    rdr_features = ['reflectivity']
    radio_features = ['liquid']
    
    
    meso = data[meso_features] 
    rdr = data[rdr_features] 
    radio = data[radio_features] 
    y = data[y_features] 
    
    # read the radar images 
    
    if not args.MDradar:
    # # Unpack rdr data 
        rdr = pd.DataFrame(rdr['reflectivity'].values.tolist(), columns=['refl_'+str(i+1) for i in range(23)], index=rdr.index)
        
        # # Try pandas interpolate, if cant fill assume no cloud cover  
        rdr = rdr.drop(labels=['refl_20','refl_21', 'refl_22', 'refl_23'], axis=1)
        rdr = rdr.interpolate(method='linear', axis=0)
        rdr = rdr.fillna(0)
    else:
        rdr = rdr.map(lambda x: get_radar_images(x,args))
    
        

    # unpack radiometer data 
    radio = pd.DataFrame(radio['liquid'].values.tolist(), columns=['liquid_'+str(i+1) for i in range(173)], index=radio.index)
    
    # Interpolate the radiometer data 
    radio = radio.interpolate(method='linear', axis=0) 
    
    # Normalize the data 
    meso = (meso - meso.mean())/meso.std() 
    rdr = (rdr - rdr.mean())/rdr.std() 
    radio = (radio - radio.mean())/radio.std() 
    
    # Drop columns that have NaNs 
    meso = meso.dropna(axis=1) 
    rdr = rdr.dropna(axis=1) 
    radio = radio.dropna(axis=1) 
    
    # # Pack the data into tuples 
    meso_tensor =tf.convert_to_tensor(meso.values, dtype=tf.float32)
    rdr_tensor = tf.convert_to_tensor(rdr.values, dtype=tf.float32) 
    radio_tensor = tf.convert_to_tensor(radio.values, dtype=tf.float32) 
    y_tensor = tf.convert_to_tensor(y.values, dtype=tf.float32) 
    
    sample_weights = build_weighted_examples(y.values) 
    
    dataset = tf.data.Dataset.from_tensor_slices(((meso_tensor, rdr_tensor, radio_tensor), y_tensor, sample_weights))
    
    return dataset

### DATA PREPROCESSING FUNCTIONS ### 

def build_weighted_examples(y):
    '''
    This function will build the weighted examples for the model.
    The aim is to create a high weight for the examples where the rainfall rate is high and low weight for the examples where the rainfall rate is low. 

    We will be using a set rainfall rate as a max to assign these weights. As the max rainfall rate in the dataset is 100 mm/hr, we will use this as the max. 

    '''

    max_rainfall = 5.0
    weights = np.zeros(y.shape) 

    weights = y / max_rainfall
    
    # Bounding the weights between 0.0001 and 0.5 
    weights = np.where(weights > 0.5, 0.5, weights)
    weights = np.where(weights < 0, 0.0001, weights)
    
    
    # weights = 1 - ((max_rainfall - y)/max_rainfall)

    # In rare case (think flooding) where the rainfall rate is more than 100 mm/hr, we will assign a weight of 1.0 
    # weights[y > max_rainfall] = 1.0 

    return weights 

def split_data(data):
    '''
    This function will split the data into training and testing sets. 
    '''
    # Split the data into training and testing sets. 
    
    data = data.shuffle(buffer_size=100)
    
    train = data.take(int(0.7*len(data)))
    val = data.skip(int(0.7*len(data))).take(int(0.15*len(data))) 
    test = data.skip(int(0.85*len(data))) 
    
    train = train.shuffle(buffer_size=100, reshuffle_each_iteration=True).repeat().batch(256)
    val = val.batch(256)
    return train, val, test

def get_radar_images(x, args): 
    '''
    This function will take a single column of radar data and convert it into a 2D image. 
    '''
    # Get the radar image 
    
    image_path = '/home/vishnupk/ai2es/vishnupk/mesonet/radar_images/' + args.station + '/'
    
    x = x.split('/')[-1]
    
    data = np.load(image_path + x + '.npy') 
    
    return data
    

### EXECTUTION FUNCTIONS ###

def build_model(data):
    '''
    This function will build the model for the experiment. 
    '''
    # tf.keras.backend.clear_session()
    
    for i in data:
        meso_shape = i[0][0].shape
        rdr_shape = i[0][1].shape
        radio_shape = i[0][2].shape
    
    # Build the model 
    
    meso_input = tf.keras.layers.Input(shape=meso_shape, name='meso_input') 
    rdr_input = tf.keras.layers.Input(shape=rdr_shape, name='rdr_input') 
    radio_input = tf.keras.layers.Input(shape=radio_shape, name='radio_input') 
    
    kernel = tf.keras.regularizers.l2(0.01)
    
    #############################
    #### COMBINED MODEL ####
    #### MAY DELETE AFTER TESTING ####
    
    
    
    combined = tf.keras.layers.concatenate([meso_input, rdr_input, radio_input])
    
    combined = tf.keras.layers.Dense(128, activation='elu', kernel_regularizer = kernel)(combined) 
    combined = tf.keras.layers.BatchNormalization()(combined) 
    combined= tf.keras.layers.Dropout(0.5)(combined)
    combined = tf.keras.layers.Dense(32, activation='elu', kernel_regularizer = kernel)(combined) 
    combined = tf.keras.layers.BatchNormalization()(combined) 
    combined= tf.keras.layers.Dropout(0.5)(combined)
    combined = tf.keras.layers.Dense(8, activation='elu', kernel_regularizer = kernel)(combined) 
    
    output = tf.keras.layers.Dense(1, activation='elu')(combined) 
    output = output + 1 # ELU + 1
    

    #############################
    # meso = tf.keras.layers.Dense(16, activation='elu', kernel_regularizer = kernel)(meso_input)
    # # meso = tf.keras.layers.Dropout(0.5)(meso) 
    # meso = tf.keras.layers.BatchNormalization()(meso)
    # meso = tf.keras.layers.Dense(8, activation='elu', kernel_regularizer = kernel)(meso) 
    
    # rdr = tf.keras.layers.Dense(16, activation='elu', kernel_regularizer = kernel)(rdr_input) 
    # # rdr = tf.keras.layers.Dropout(0.5)(rdr)
    # rdr = tf.keras.layers.BatchNormalization()(rdr)
    # rdr = tf.keras.layers.Dense(8, activation='elu', kernel_regularizer = kernel)(rdr) 
    
    # radio = tf.keras.layers.Dense(16, activation='elu', kernel_regularizer = kernel)(radio_input) 
    # radio = tf.keras.layers.BatchNormalization()(radio)
    # # radio = tf.keras.layers.Dropout(0.5)(radio)
    # radio = tf.keras.layers.Dense(8, activation='elu', kernel_regularizer = kernel)(radio)
    
    # combined = tf.keras.layers.concatenate([meso, rdr, radio]) 
    
    # # flatten the combined tensor 
    # combined = tf.keras.layers.Flatten()(combined) 
    # combined = tf.keras.layers.BatchNormalization()(combined)
    # # Add more layers 
    # combined = tf.keras.layers.Dense(8, activation='elu', kernel_regularizer = kernel)(combined) 
    # # combined = tf.keras.layers.Dense(4, activation='elu', kernel_regularizer = tf.keras.regularizers.l1_l2(l1=1e-5, l2=1e-4))(combined)
    # # combined = tf.keras.layers.Dropout(0.2)(combined)
    # output = tf.keras.layers.Dense(1, activation='elu')(combined) 
    
    # output = output + 1 # ELU + 1 
    
    model = tf.keras.Model(inputs=[meso_input, rdr_input, radio_input], outputs=output) 
    
    # Learning rate scheduler 
    learning_rate_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
    initial_learning_rate=args.lr,
    decay_steps=1000,
    decay_rate=args.lr_decay,
    )
    
        # Compile the model 
    opt = keras.optimizers.Adam(learning_rate = learning_rate_schedule, clipnorm=args.clipnorm)
    model.compile(optimizer=opt, loss= 'mse', metrics=[keras.metrics.RootMeanSquaredError(), keras.metrics.MeanAbsoluteError()])  
    
    return model

def overfit_model(data):
    '''
    This function will build the model for the experiment. 
    '''
    # tf.keras.backend.clear_session()
    
    for i in data:
        meso_shape = i[0][0].shape
        rdr_shape = i[0][1].shape
        radio_shape = i[0][2].shape
    
    # Build the model 
    
    meso_input = tf.keras.layers.Input(shape=meso_shape, name='meso_input') 
    rdr_input = tf.keras.layers.Input(shape=rdr_shape, name='rdr_input') 
    radio_input = tf.keras.layers.Input(shape=radio_shape, name='radio_input') 
    
    kernel = tf.keras.regularizers.l2(0.0001)
    
    meso = tf.keras.layers.Dense(128, activation='elu', kernel_regularizer = kernel)(meso_input)
    # meso = tf.keras.layers.Dropout(0.5)(meso) 
    meso = tf.keras.layers.BatchNormalization()(meso)
    meso = tf.keras.layers.Dense(64, activation='elu', kernel_regularizer = kernel)(meso)
    meso = tf.keras.layers.BatchNormalization()(meso)
    meso = tf.keras.layers.Dense(32, activation='elu', kernel_regularizer = kernel)(meso) 
    meso = tf.keras.layers.BatchNormalization()(meso)
    meso = tf.keras.layers.Dense(16, activation='elu', kernel_regularizer = kernel)(meso)
    meso = tf.keras.layers.BatchNormalization()(meso)
    meso = tf.keras.layers.Dense(8, activation='elu', kernel_regularizer = kernel)(meso) 
    
    rdr = tf.keras.layers.Dense(16, activation='elu', kernel_regularizer = kernel)(rdr_input) 
    # rdr = tf.keras.layers.Dropout(0.5)(rdr)
    rdr = tf.keras.layers.BatchNormalization()(rdr)
    rdr = tf.keras.layers.Dense(8, activation='elu', kernel_regularizer = kernel)(rdr) 
    
    radio = tf.keras.layers.Dense(128, activation='elu', kernel_regularizer = kernel)(radio_input) 
    radio = tf.keras.layers.BatchNormalization()(radio)
    radio = tf.keras.layers.Dense(64, activation='elu', kernel_regularizer = kernel)(radio) 
    radio = tf.keras.layers.BatchNormalization()(radio) 
    radio = tf.keras.layers.Dense(32, activation='elu', kernel_regularizer = kernel)(radio) 
    radio = tf.keras.layers.BatchNormalization()(radio) 
    radio = tf.keras.layers.Dense(16, activation='elu', kernel_regularizer = kernel)(radio) 
    radio = tf.keras.layers.BatchNormalization()(radio) 
    # radio = tf.keras.layers.Dropout(0.5)(radio)
    radio = tf.keras.layers.Dense(8, activation='elu', kernel_regularizer = kernel)(radio)
    
    combined = tf.keras.layers.concatenate([meso, rdr, radio]) 
    
    # flatten the combined tensor 
    combined = tf.keras.layers.Flatten()(combined) 
    combined = tf.keras.layers.BatchNormalization()(combined)
    # Add more layers 
    combined = tf.keras.layers.Dense(8, activation='elu', kernel_regularizer = kernel)(combined) 
    # combined = tf.keras.layers.Dense(4, activation='elu', kernel_regularizer = tf.keras.regularizers.l1_l2(l1=1e-5, l2=1e-4))(combined)
    # combined = tf.keras.layers.Dropout(0.2)(combined)
    output = tf.keras.layers.Dense(1, activation='elu')(combined) 
    
    # output = output + 1 # ELU + 1 
    
    model = tf.keras.Model(inputs=[meso_input, rdr_input, radio_input], outputs=output) 
    
        # Learning rate scheduler 
    learning_rate_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
    initial_learning_rate=args.lr,
    decay_steps=1000,
    decay_rate=args.lr_decay,
    )
    
        # Compile the model 
    opt = keras.optimizers.Adam(learning_rate = learning_rate_schedule, clipnorm=args.clipnorm)
    model.compile(optimizer=opt, loss= 'mse', metrics=[keras.metrics.RootMeanSquaredError(), keras.metrics.MeanAbsoluteError()])  
    
    
    
    return model 

def rmse_weighted_loss(y_true, y_pred):
    '''
    This function will define a custom loss function for the model. 
    '''
    import numpy as np 
    
    false_positive = 0.1 
    false_negative = 0.1
    
    # Calculate the squared difference
    squared_difference = tf.square(y_true - y_pred)
    
    # Calculate the weighted squared difference
    
    # Build the weights for the loss function 
    weights = tf.math.log(1.1 + y_true)

    # Calculate the squared difference 
    squared_difference = tf.square(y_true - y_pred) 
    
    # Calculate the weighted squared difference 
    weighted_squared_difference = squared_difference * weights 
    
    
    return tf.reduce_mean(weighted_squared_difference)

def weighted_loss(y_true, y_pred):
    
    max_rainfall = 5.0 
    weights = tf.math.log(1.1 + y_true) / tf.math.log(1.1 + max_rainfall)

    # weights = np.log(1 + y_true) / np.log(1 + max_rainfall)
    weights = tf.where(weights > 0.5, 0.5, weights)
    weights = tf.where(weights < 0.1, 0.1, weights)
    
    # compute mse 
    return tf.reduce_mean(tf.square(y_true - y_pred) * weights) 

def execute_exp(args):
    '''
    This function will execute the experiment. 
    '''
    # Load the data
    print('Loading the data...')
    df = load_data(args)
    
    # print(ds.head(5))
    # Filter the data
    print('Filtering the data...')
    ds = filter_data(df, args)
    
    print(ds)
    
    train_ds, val_ds, test_ds = split_data(ds) 
    # Build the model 
    
    model = build_model(ds.take(1))
    # model = overfit_model(ds.take(1)) 
    
    keras.utils.plot_model(model,to_file='model_plot.png', show_shapes=True, show_layer_names=True, expand_nested=False) 
    
    # Log the models to Wandb 
    wandb.log({'model_graph': wandb.Image('model_plot.png')})
    
    model.summary()
    
    # Run the model
    print('Running the model...')
    
    train_ds = train_ds.prefetch(buffer_size=tf.data.experimental.AUTOTUNE)
    val_ds = val_ds.prefetch(buffer_size=tf.data.experimental.AUTOTUNE)
    
    model.fit(train_ds, 
              epochs=args.epochs, 
              steps_per_epoch=args.steps_per_epoch,
              verbose=1,
              validation_data=val_ds, 
              callbacks=[keras.callbacks.EarlyStopping(patience=args.patience, restore_best_weights=True),
                         wandb.keras.WandbMetricsLogger(),
                         wandb.keras.WandbModelCheckpoint(filepath='/scratch/vishnupk/wandb/models/radiometer_{epoch:02d}_{val_loss:.2f}.keras',
                                                          monitor='val_loss', verbose=0, mode='min', save_best_only=False)]
    )
    
    
    # model.save('/scratch/vishnupk/models/radiometer_model_test.h5')
    # test_eval = model.evaluate(test_ds)
    # y = test_ds[1]
    y = list(test_ds.as_numpy_iterator())    
    y = np.array([i[1] for i in y])
    y = np.squeeze(y)
    test_ds = test_ds.batch(1)
    predictions = model.predict(test_ds) 
    predictions = np.squeeze(predictions)
    print(predictions.shape)
    eval = model.evaluate(test_ds)
    print(eval)
    
    ds = ds.batch(1)
    all_preds = model.predict(ds)
    all_preds = np.squeeze(all_preds) 
    
    y_all = list(ds.as_numpy_iterator())
    y_all = np.array([i[1] for i in y_all])
    y_all = np.squeeze(y_all) 

    create_scatter_plot(y_all, all_preds, all = True) 
    create_scatter_plot(y, predictions)
    
    create_time_series_plot(y_all, all_preds, index = df.index)
    # wandb.log({ 'Test RMSE': [2]})
    # calculate rmse 
    
    fvaf_train = 1 - np.sum((y_all - all_preds)**2) / (np.sum((y_all - np.mean(y_all))**2)/len(y_all)) 
    fvaf_test = 1 - np.sum((y - predictions)**2) / (np.sum((y - np.mean(y))**2)/len(y))
    # compute FVAF
    # fvaf_train = 1 - np.sum((y_all - all_preds)**2) / np.sum((y_all - np.mean(y_all))**2) 
    wandb.log({'FVAF': fvaf_train})
    # fvaf_test = 1 - np.sum((y - predictions)**2) / np.sum((y - np.mean(predictions))**2) 
    wandb.log({'FVAF Test': fvaf_test})
    
    print('FVAF Train:', fvaf_train)
    print('FVAF Test:', fvaf_test)
    
    # rmse = np.sqrt(np.mean((y - predictions)**2)) 
    # wandb.log({'Test RMSE': rmse}) 
    print('Test Evaluation Completed...')
    # print(test_eval)
    
    
    # y = np.array(y)
    # predictions = np.array(predictions)
    
    # Plot the results 
    # table = wandb.Table(data=[y,predictions], columns = ['Actual', 'Model Output'])
    # wandb.log({'scatter_plot': wandb.plot.scatter(table, 'Actual', 'Model Output')})
    
    # Save the model 
    
    
    return None

### PLOTTING FUNCTIONS ### 

def create_scatter_plot(actual, predicted, all = False): 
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
    plt.grid(True) 
    
    if all:
        plt.title('Actual vs Predicted Rainfall Rate (All Data)')
        plt.savefig('actual_vs_predicted_all.png')  
        wandb.log({'Scatter Plot All': wandb.Image('actual_vs_predicted_all.png')}) 
    else:
        plt.title('Actual vs Predicted Rainfall Rate (Test Data)') 
        plt.savefig('actual_vs_predicted.png')
        wandb.log({'Scatter Plot': wandb.Image('actual_vs_predicted.png')})
    
    return None 

def create_time_series_plot(actual, predicted, index = None): 
    '''
    This function will create a time series plot of the actual vs the predicted values. 
    '''
    import matplotlib.pyplot as plt
    print('Creating Time Series Plot...')
    print(actual.shape, predicted.shape)
    if actual.shape[0] != predicted.shape[0]: 
        print('Actual and Predicted values do not have the same shape.')
        return None
    
    plt.figure(figsize=(10,10))
    if index is not None:
        plt.plot(index, actual, label='Actual', color='blue')
        plt.plot(index, predicted, label='Predicted', color='red')
    else: 
        plt.plot(actual, label='Actual', color='blue')
        plt.plot(predicted, label='Predicted', color='red')
    
    plt.xlabel('Time') 
    plt.ylabel('Rainfall Rate (mm/hr)') 
    plt.title('Actual vs Predicted Rainfall Rate') 
    plt.grid(True) 
    plt.legend()
    plt.savefig('actual_vs_predicted_time_series.png') 
    wandb.log({'Time Series Plot': wandb.Image('actual_vs_predicted_time_series.png')}) 
    plt.show() 

    return None

### MAIN FUNCTION ### 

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
    