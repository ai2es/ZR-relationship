# Merge all the months of the dataset into a single dataframe 

# read all the files in the directory 
import os 
import pandas as pd

dir = '/home/vishnupk/ai2es/vishnupk/mesonet/rainy_days/2021/'

# Get all the files in the directory 
files = os.listdir(dir) 

# Keep files starting with rr
files = [f for f in files if f.startswith('rr')] 

print(sorted(files))

# merge all the files into a single dataframe 
df = pd.concat([pd.read_pickle(dir + f) for f in files]) 

print(df.head()) 
print(df.tail()) 

# Save the dataframe 
df.to_pickle('/home/vishnupk/ai2es/vishnupk/mesonet/VOOR_2021.pkl') 