import argparse
import os 
import datetime 

def create_parser():
    '''
    @param: None
    @return: parser object
    
    This function creates a parser object that will be used to parse the arguments from the txt file. 
    
    For this project, we have 3 data sources and We need paths for all 3 data sources: 
    --radar_path: path to the raw radar data 
    --mesonet_path: path to the mesonet data 
    --radiometer_path: path to the radiometer data 
    
    
    
    '''
    
    parser = argparse.ArgumentParser(description='Process arguments from txt file', fromfile_prefix_chars='@') 
    
    
    # Paths for data sources and saving paths 
    parser.add_argument('--radar_path', type=str, default='/home/vishnupk/ai2es/vishnupk/mesonet/radar_images/', help='Path to the raw radar data')
    parser.add_argument('--mesonet_path', type=str, default='/home/vishnupk/ai2es/vishnupk/mesonet/radar/', help='Path to the mesonet data')
    parser.add_argument('--radiometer_path', type=str, default='/home/vishnupk/ai2es/vishnupk/mesonet/radiometer/', help='Path to the radiometer data')
    
    # Data parameters and time frames for the data sources  
    # try to provide the end time as the end of year like 2021-12-31 23:59:59 instead of 2022-01-01 00:00:00.
    # this simplifies the data processing and avoids additional search for the data.     
    parser.add_argument('--start_time', type=str, default='2018-01-01 00:00:00', help='Start time for the data Format: YYYY-MM-DD HH:MM:SS') 
    parser.add_argument('--end_time', type=str, default='2022-01-01 00:00:00', help='End time for the data Format: YYYY-MM-DD HH:MM:SS') 
    parser.add_argument('--station', type=str, default='BRON', help='Station name for the mesonet data')
    
    # Cache paths for the processed data 
    # TODO: Add cache to the code 
    parser.add_argument('--cache_path', type=str, default=None,  help='Path to the cache directory') 
    
    
     
    
    return parser.parse_args()

def load_radar_data():
    '''
    @param: args: parser object that contains the paths to the data sources 
    @return: radar_data 
    
    This function loads the radar data from the path provided in the parser object.  
    it handles data loading for multiple years and multiple files.  
    '''
    path = args.radar_path 
    
    print(path)
    data = None 
    
    
    return data

def load_mesonet_data():
    '''
    @param: args: parser object that contains the paths to the data sources 
    @return: mesonet_data 
    
    This function loads the mesonet data from the path provided in the parser object.  
    it handles data loading for multiple years and multiple files.  
    '''
    path = args.mesonet_path 
    
    print(path)
    data = None 
    
    return data

def load_radiometer_data(): 
    '''
    @param: args: parser object that contains the paths to the data sources 
    @return: radiometer_data 
    
    This function loads the radiometer data from the path provided in the parser object.  
    it handles data loading for multiple years and multiple files.  
    '''
    path = args.radiometer_path 
    
    print(path)
    data = None 
    
    return data

# TODO: Add load from cache to the code. 
def load_from_cache():
    
    return None 

def load_data(args):
    '''
    @param: args: parser object that contains the paths to the data sources   
    @return: radar_data, mesonet_data, radiometer_data 
    
    This function loads the data from the paths provided in the parser object. 
    
    '''
    
    # Check if the paths exist 
    if not os.path.exists(args.radar_path):
        raise ValueError(f"The radar path {args.radar_path} does not exist")
    
    
    if not os.path.exists(args.mesonet_path):
        raise ValueError(f"The mesonet path {args.mesonet_path} does not exist")
    
    
    if not os.path.exists(args.radiometer_path):
        raise ValueError(f"The radiometer path {args.radiometer_path} does not exist")
    
    
    radar_data = load_radar_data()
    mesonet_data = load_mesonet_data() 
    radiometer_data = load_radiometer_data() 
    
    # Load the data from the paths 
    
    return radar_data, mesonet_data, radiometer_data

if __name__ == '__main__':
    
    # Make the parser object global so we have access to the arguments in other functions 
    global args 
    args = create_parser()
    
    radar_data, mesonet_data, radiometer_data = load_data(args) 
    

    
    