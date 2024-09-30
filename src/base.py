#### IMPORTS ####
from ast import mod
from cgi import test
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

####### CURRENTLY USING run_model.py or run_nn.py TO RUN THE CODE #######
# TODO: Clean up the code and make it more modular, make this base file the main file to run the code.  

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
    
    # Experiment Arguments 
    parser.add_argument('--nogo', action='store_true', help='Do not run the model.')
    parser.add_argument('--epochs', type=int, default=10000, help='Number of epochs to run the model for.')
    parser.add_argument('--steps_per_epoch', type=int, default=100, help='Number of steps per epoch.')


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
    #TODO: Add more to the run name.
    
    name = args.station
    
    if args.epochs<100:
        name += '_test'

    
    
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
    mesonet_data = pd.read_pickle('/home/vishnupk/ai2es/vishnupk/dataset/BRON_2021.pkl')
    radiometer_data = xr.open_dataset('/home/vishnupk/ai2es/vishnupk/mesonet/radiometer/radiometer2021.nc')
    
    radiometer_data = radiometer_data.sel(station='PROF_BRON')
    liquid = radiometer_data.liquid
    mesonet_data['date'] = mesonet_data.index
    mesonet_data['liquid'] = mesonet_data['date'].apply(lambda x: liquid.sel(time=x, method='nearest').data)
    mesonet_data['cos_time_of_day'] = mesonet_data['date'].apply(lambda x: np.cos((x.hour + x.minute/60)/24))
    mesonet_data['cos_time_of_year'] = mesonet_data['date'].apply(lambda x: np.cos(x.dayofyear/365)) 
    mesonet_data['sin_time_of_day'] = mesonet_data['date'].apply(lambda x: np.sin((x.hour + x.minute/60)/24))
    mesonet_data['sin_time_of_year'] = mesonet_data['date'].apply(lambda x: np.sin(x.dayofyear/365)) 
    
    return mesonet_data 
            
### DATA FILTERING FUNCTIONS ### 

def filter_data(data):
    '''
    This function will filter the data for the experiment. 
    '''
    # Filter the data 
    
    data = data.fillna(-9999)  
    
    meso_features = ['elev', 'tair', 'ta9m', 'tslo', 'relh', 'srad', 
                'pres', 'wspd_sonic', 'wmax_sonic', 'wssd_sonic', 'wdir_sonic',
                'wdsd_sonic', 'wspd_prop', 'wmax_prop', 'wssd_prop', 'wdir_prop',
                'wdsd_prop', 'wspd_merge', 'wmax_merge', 'wssd_merge', 'wdir_merge',
                'wdsd_merge', 'ts05', 'ts25', 'ts50', 'sm05', 'sm25', 'sm50', 'frozen05', 'frozen25',
                'frozen50', 'snow_depth', 'time_of_day', 'time_of_year']
    
    y_features = ['precip_rate']
    rdr_features = ['reflectivity']
    radio_features = ['liquid']
    
    
    meso = data[meso_features] 
    rdr = data[rdr_features] 
    radio = data[radio_features] 
    y = data[y_features] 
    
    # Unpack rdr data 
    rdr = pd.DataFrame(rdr['reflectivity'].values.tolist(), columns=['refl_'+str(i+1) for i in range(23)], index=rdr.index)
    radio = pd.DataFrame(radio['liquid'].values.tolist(), columns=['liquid_'+str(i+1) for i in range(173)], index=radio.index)
    
    rdr = rdr.fillna(-9999)
    radio = radio.fillna(-9999)
    
    # Pack the data into tuples 
    meso_tensor =tf.convert_to_tensor(meso.values, dtype=tf.float32)
    rdr_tensor = tf.convert_to_tensor(rdr.values, dtype=tf.float32) 
    radio_tensor = tf.convert_to_tensor(radio.values, dtype=tf.float32) 
    y_tensor = tf.convert_to_tensor(y.values, dtype=tf.float32) 
    
    dataset = tf.data.Dataset.from_tensor_slices(((meso_tensor, rdr_tensor, radio_tensor), y_tensor))
    
    return dataset

def split_data(data):
    '''
    This function will split the data into training and testing sets. 
    '''
    # Split the data into training and testing sets. 
    
    train = data.take(int(0.7*len(data)))
    val = data.skip(int(0.7*len(data))).take(int(0.15*len(data))) 
    test = data.skip(int(0.85*len(data))) 
    
    train = train.shuffle(buffer_size=10000, reshuffle_each_iteration=True).batch(32).repeat()
    val = val.batch(32)
    return train, val, test

### EXECTUTION FUNCTIONS ###

def build_model(ds):
    '''
    This function will build the model for the experiment. 
    '''
    tf.keras.backend.clear_session()
    # Build the model 
    
    meso_input = tf.keras.layers.Input(shape=(34,), name='meso_input') 
    rdr_input = tf.keras.layers.Input(shape=(23,), name='rdr_input') 
    radio_input = tf.keras.layers.Input(shape=(173,), name='radio_input') 
    
    meso = tf.keras.layers.Dense(128, activation='elu')(meso_input) 
    meso = tf.keras.layers.Dense(64, activation='elu')(meso) 
    meso = tf.keras.layers.Dense(32, activation='elu')(meso) 
    
    rdr = tf.keras.layers.Dense(128, activation='elu')(rdr_input) 
    rdr = tf.keras.layers.Dense(64, activation='elu')(rdr) 
    rdr = tf.keras.layers.Dense(32, activation='elu')(rdr) 
    
    radio = tf.keras.layers.Dense(128, activation='elu')(radio_input) 
    # Convert all inputs to 0 
    if not args.radiometer:
        radio = tf.keras.layers.Lambda(lambda x: tf.zeros_like(x))(radio) 
        
    radio = tf.keras.layers.Dense(64, activation='elu')(radio) 
    radio = tf.keras.layers.Dense(32, activation='elu')(radio) 
    
    combined = tf.keras.layers.concatenate([meso, rdr, radio]) 
    
    combined = tf.keras.layers.Dense(128, activation='elu')(combined) 
    combined = tf.keras.layers.Dense(64, activation='elu')(combined) 
    combined = tf.keras.layers.Dense(32, activation='elu')(combined) 
    
    output = tf.keras.layers.Dense(1, activation='linear')(combined) 
    
    model = tf.keras.Model(inputs=[meso_input, rdr_input, radio_input], outputs=output) 
    
    model.compile(optimizer='adam', loss='mse', metrics=[keras.metrics.RootMeanSquaredError()]) 
    
    return model

def execute_exp(args):
    '''
    This function will execute the experiment. 
    '''
    # Load the data
    print('Loading the data...')
    ds = load_data(args)
    
    # print(ds.head(5))
    # Filter the data
    print('Filtering the data...')
    ds = filter_data(ds)
    
    train_ds, val_ds, test_ds = split_data(ds) 
    # Build the model 
    
    model = build_model(ds)
    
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
              callbacks=[keras.callbacks.EarlyStopping(patience=40, restore_best_weights=True),
                         wandb.keras.WandbMetricsLogger(),
                         wandb.keras.WandbModelCheckpoint(filepath='/scratch/vishnupk/wandb/models/radiometer_{epoch:02d}_{val_loss:.2f}.keras',
                                                          monitor='val_loss', verbose=0, mode='min', save_best_only=False)]
    )
    
    print('Data has been evaluated')

    x, y = zip(*test_ds)
    
    # test_eval = model.evaluate(test_ds)
    # predictions = model.predict(x) 
    # wandb.log({ 'Test RMSE': test_eval[2]})
    # calculate rmse 
    
    # rmse = np.sqrt(np.mean((y - predictions)**2)) 
    # wandb.log({'Test RMSE': rmse}) 
    
    # print('Test Evaluation')
    # print(test_eval)
    
    
    # y = np.array(y)
    # predictions = np.array(predictions)
    
    # Plot the results 
    # table = wandb.Table(data=[y,predictions], columns = ['Actual', 'Model Output'])
    # wandb.log({'scatter_plot': wandb.plot.scatter(table, 'Actual', 'Model Output')})
    
    # Save the model 
    
    
    return None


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
    