import tensorflow as tf 
import glob 
import os 

def load_dataset(file_path): 
    # search in subfolders for files as the dataset might be stored in subfolders 

    folders = sorted(glob.glob(os.path.join(file_path, '2022')))  # Get all the folders in the directory

    files = []
    for folder in folders:
        files.extend(glob.glob(os.path.join(folder, '*_tfdataset')))  # Get all the tfdataset files in each subfolder
    files = sorted(files)
    if not files:
        raise FileNotFoundError(f"No dataset files found in {args.dataset_path}. Please check the path and ensure the dataset is created.")

    # if files are found, print the number of files found and load them as a tf.data.Dataset 
    print(f"Found {len(files)} dataset files.")
    # Load the dataset files into a tf.data.Dataset
    
    # print(files) # Print the files found for debugging purposes 


    # Load all dataset files into a single tf.data.Dataset
    datasets =[]
    for i, file in enumerate(files):
        temp_data = tf.data.Dataset.load(file)
        print(f"Loaded dataset from {file}.")
        temp_data = temp_data.map(check_nan, num_parallel_calls=tf.data.AUTOTUNE)
        count = 0 
        for inputs, y in temp_data:
            # print(f"Sample {count}:")
            # print("Inputs:", {k: v.numpy() for k, v in inputs.items()})
            if isinstance(y, (tuple, list)):
                pass
                # print("Labels:", [label.numpy() for label in y])
            else:
                pass
                # print("Labels:", y.numpy())
            count += 1
        # print(f"Total samples checked: {count}")

    return None  

def check_nan(inputs, y):
    inputs = {k: tf.debugging.check_numerics(v, f'Input {k}') for k, v in inputs.items()}
    # If y is a tuple/list, check only float tensors
    if isinstance(y, (tuple, list)):
        y_checked = []
        for i, label in enumerate(y):
            if label.dtype.is_floating:
                label = tf.debugging.check_numerics(label, f'Label {i}')
            y_checked.append(label)
        y = tuple(y_checked)
    elif y.dtype.is_floating:
        y = tf.debugging.check_numerics(y, 'Labels')
    # else: skip check for int labels
    return inputs, y

if __name__ == "__main__":
    # Test the check_nan function
    
    load_dataset('/home/vishnupk/ai2es/vishnupk/mesoformer/radar/')

