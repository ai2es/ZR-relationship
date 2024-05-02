import argparse

def create_parser():
    '''
    Create argument parser
    '''
    # Create an argument parser
    parser = argparse.ArgumentParser(description='Parser for Data', fromfile_prefix_chars='@')

    # Add arguments for year, month, day, and location of the data. 
    parser.add_argument('--year', type=int, default = 2021, help='Year of the data')
    parser.add_argument('--month', type=int, default = 5, help='Month of the data')
    parser.add_argument('--day', type=int, default = 20,help='Day of the data')
    parser.add_argument('--hour', type=str, default = "*", help='Hour of the data in string format') # Hour is defined as a string because we can have multiple hours.
    # parser.add_argument('--minute', type=int, default = 0, help='Minute of the data')
    # parser.add_argument('--second', type=int, default = 0, help='Second of the data')
    parser.add_argument('--location', type=str, default = None, help='Location of the radar data') # if None will take the closest radar location to the mesonet location
    parser.add_argument('--mesonet_location', type=str, default = "VOOR", help='Location of the data')
    parser.add_argument('--storePath', type=str, default = '/ourdisk/hpc/ai2es/vishnupk/radar/NEXRAD', help='Path to store the radar data')
    return parser

if __name__ == "__main__":
    args = create_parser().parse_args()
    # print(args)
    