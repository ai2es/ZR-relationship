import keras 
import pandas as pd 
import numpy as np 
import matplotlib.pyplot as plt 
import os 
import time 

# Keras 
from keras.layers import InputLayer, Dense, Dropout 


    
class Problem_Solver():
    def __init__(self, example, problem, architecture=None): 
        self.example = example  
        self.problem = problem 
        self.architecture = None 
        
    def extract_number_of_stacks(self):
        '''
        @return the number of inputs and outputs 
        
        Extracts the example from the problem solver and 
        returns the number of stacks required to solve the example.  
        '''
        
        stacks = 1 # a minimum of 1 stack is required to solve the problem 
        
        # Let's check the number of inputs 
        if len(self.example[0]) > 1: 
            stacks += 1 
        
        return stacks 
    

def DenseBlock(units, activation, dropout=None): 
    '''
    @param units: int, number of units in the dense layer
    @param activation: str, activation function to use 
    @param dropout: float, dropout rate 
    