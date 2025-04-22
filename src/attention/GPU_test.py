import tensorflow as tf 
import os 

os.environ["CUDA_VISIBLE_DEVICES"] = "0" # Enable GPU


# check if GPU is available 
# Turn off GPU?
if "CUDA_VISIBLE_DEVICES" not in os.environ.keys():
    tf.config.set_visible_devices([], 'GPU')
    print('NO VISIBLE DEVICES!!!!')

# GPU check
visible_devices = tf.config.get_visible_devices('GPU') 
n_visible_devices = len(visible_devices)
print('GPUS:', visible_devices)
if n_visible_devices > 0:
    for device in visible_devices:
        tf.config.experimental.set_memory_growth(device, True)
    print('We have %d GPUs\n'%n_visible_devices)
else:
    print('NO GPU')