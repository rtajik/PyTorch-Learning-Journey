import torch
from torch.utils.data import Subset, TensorDataset
import numpy as np

def to_device(train_data, num_train_subset, test_data, num_test_subset, device):
    generator = torch.Generator().manual_seed(42)
    try:
        train_indices = torch.randperm(len(train_data), generator = generator)[:num_train_subset]
    except:
        train_indices = torch.randperm(len(train_data), generator = generator)

    try:
        test_indices = torch.randperm(len(test_data), generator = generator)[:num_test_subset]
    except:
        test_indices = torch.randperm(len(test_data), generator = generator)

    train_subset = Subset(train_data, train_indices.tolist())
    test_subset = Subset(test_data, test_indices.tolist())

    X_train = []
    y_train = []

    for i, (X, y) in enumerate(train_subset):
        X_train.append(X)
        y_train.append(y)

    X_test = []
    y_test = []
    for i, (X, y) in enumerate(test_subset):
        X_test.append(X)
        y_test.append(y)

    X_train = torch.tensor(np.array(X_train), dtype = torch.float).to(device)
    y_train = torch.tensor(np.array(y_train), dtype = torch.long).to(device)
    train_data = TensorDataset(
        X_train,
        y_train,
    )

    X_test = torch.tensor(np.array(X_test), dtype = torch.float).to(device)
    y_test = torch.tensor(np.array(y_test), dtype = torch.long).to(device)
    test_data = TensorDataset(
        X_test,
        y_test,
)

    return train_data, test_data

