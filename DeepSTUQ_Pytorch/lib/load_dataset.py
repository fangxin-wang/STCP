import os
import numpy as np

def load_st_dataset(dataset):
    #output B, N, D
    if dataset == 'PEMS04':
        data_path = os.path.join('./data/PEMS04/pems04.npz')
        data = np.load(data_path)['data'][:, :, 0]  #onley the first dimension, traffic flow data
    elif dataset == 'PEMS08':
        data_path = os.path.join('./data/PEMS08/pems08.npz')
        data = np.load(data_path)['data'][:, :, 0]  #onley the first dimension, traffic flow data
    elif dataset in ['PEMS03', 'PEMS03w']:
        # Load custom PEMS03 data from text files (both variants use same parameters)
        if dataset == 'PEMS03':
            data_path = os.path.join('./data/PEMS03_top_12.txt')
            distance_path = os.path.join('./data/PEMS03_top_12_D.txt')
        else:  # PEMS03w
            data_path = os.path.join('./data/PEMS03_w12.txt')
            distance_path = os.path.join('./data/PEMS03_w12_D.txt')
        
        # Load traffic flow data
        data = np.loadtxt(data_path)  # shape: [time_steps, num_nodes]
        print(f'Loaded {dataset} traffic data with shape: {data.shape}')
        
        # Load distance matrix for adjacency (optional, can be used for graph construction)
        if os.path.exists(distance_path):
            distance_matrix = np.loadtxt(distance_path)
            # Replace 'inf' with a large number for proper processing
            distance_matrix = np.where(distance_matrix == np.inf, 999999, distance_matrix)
            print(f'Loaded {dataset} distance matrix with shape: {distance_matrix.shape}')
        
        # Transpose to match expected format: [time_steps, num_nodes]
        if data.shape[0] < data.shape[1]:  # If nodes > time_steps, transpose
            data = data.T
    elif dataset == 'PEMS07':
        data_path = os.path.join('./data/PEMS07/pems07.npz')
        data = np.load(data_path)['data'][:, :, 0]  #onley the first dimension, traffic flow data        
    else:
        raise ValueError
    if len(data.shape) == 2:
        data = np.expand_dims(data, axis=-1)
    print('Load %s Dataset shaped: ' % dataset, data.shape, data.max(), data.min(), data.mean(), np.median(data))
    return data