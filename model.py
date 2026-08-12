import torch
import torch.nn as nn
from torch.utils.data import Dataset
import pickle

with open('best_params.pkl', 'rb') as f:
    params = pickle.load(f)

class CustomDataset(Dataset):
    def __init__(self, features, targets):
        self.features = features.clone().to(dtype=torch.float)/255.0
        self.targets = targets.clone().to(dtype=torch.long)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, index):
        return self.features[index].reshape(1, 28, 28), self.targets[index]

class CNNModel(nn.Module):
    def __init__(self, n_channels):
        super().__init__()
        feature_layers = [
            nn.Conv2d(in_channels=n_channels, out_channels=params['kernel1'], kernel_size=3),
            nn.BatchNorm2d(num_features=params['kernel1']),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=params['dropout1']),

            nn.Conv2d(in_channels=params['kernel1'], out_channels=params['kernel2'], kernel_size=3),
            nn.BatchNorm2d(num_features=params['kernel2']),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=params['dropout2']),
        ]
        classifier_layers = [
            nn.Flatten(),
            nn.LazyLinear(out_features=params['units1']),
            nn.BatchNorm1d(params['units1']),
            nn.ReLU(),
            nn.Dropout(p=params['dropout3']),

            nn.Linear(in_features=params['units1'], out_features=params['units2']),
            nn.BatchNorm1d(params['units2']),
            nn.ReLU(),
            nn.Dropout(p=params['dropout4']),

            nn.Linear(in_features=params['units2'], out_features=10)
        ]

        self.features = nn.Sequential(*feature_layers)
        self.classifier = nn.Sequential(*classifier_layers)

    def forward(self, features):
        x = self.features(features)
        x = self.classifier(x)
        return x