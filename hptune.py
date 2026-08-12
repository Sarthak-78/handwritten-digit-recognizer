import torch
import torch.nn as nn
import torch.optim as optim
import optuna
from torch.utils.data import DataLoader
from model import CustomDataset
from load_data import train_data, test_data
from evaluate import evaluate
import pickle

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def objective(trial):
    units1 = trial.suggest_int('units1', 32, 128)
    units2 = trial.suggest_int('units2', 32, 128)
    kernel1 = trial.suggest_int('kernel1', 32, 128)
    kernel2 = trial.suggest_int('kernel2', 32, 128)
    class Architecture(nn.Module):
        def __init__(self, n_channels):
            super().__init__()
            feature_layers = [
                nn.Conv2d(in_channels=n_channels, out_channels=kernel1, kernel_size=3),
                nn.BatchNorm2d(num_features=kernel1),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2, stride=2),
                nn.Dropout2d(p=trial.suggest_float('dropout1', 0.0, 0.25)),

                nn.Conv2d(in_channels=kernel1, out_channels=kernel2, kernel_size=3),
                nn.BatchNorm2d(num_features=kernel2),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2, stride=2),
                nn.Dropout2d(p=trial.suggest_float('dropout2', 0.0, 0.25)),
            ]
            classifier_layers = [
                nn.Flatten(),
                nn.LazyLinear(out_features=units1),
                nn.BatchNorm1d(units1),
                nn.ReLU(),
                nn.Dropout(p=trial.suggest_float('dropout3', 0.0, 0.5)),

                nn.Linear(in_features=units1, out_features=units2),
                nn.BatchNorm1d(units2),
                nn.ReLU(),
                nn.Dropout(p=trial.suggest_float('dropout4', 0.0, 0.5)),

                nn.Linear(in_features=units2, out_features=10)
            ]

            self.features = nn.Sequential(*feature_layers)
            self.classifier = nn.Sequential(*classifier_layers)

        def forward(self, features):
            x = self.features(features)
            x = self.classifier(x)
            return x

    model = Architecture(n_channels=1).to(device=device)
    lr = trial.suggest_float('lr', 1e-4, 0.01, log=True)

    OPTIMIZERS = {
        'adam': optim.Adam(model.parameters(), lr=lr),
        'rmsprop': optim.RMSprop(model.parameters(), lr=lr),
        'sgd': optim.SGD(model.parameters(), lr=lr),
        'nadam': optim.NAdam(model.parameters(), lr=lr),
    }

    optimizer = OPTIMIZERS[trial.suggest_categorical('optimizer', ['adam', 'rmsprop', 'sgd', 'nadam'])]
    criterion = nn.CrossEntropyLoss()

    train_dataset = CustomDataset(train_data.data, train_data.targets)
    batch_size = trial.suggest_categorical('batch_size', [8, 16, 32, 64, 128])
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    epochs=15

    for epoch in range(epochs):
        model.train()

        for batch_features, batch_labels in train_loader:
            batch_features = batch_features.to(device)
            batch_labels = batch_labels.to(device)

            logits = model(batch_features)
            loss = criterion(logits, batch_labels)

            optimizer.zero_grad()
            loss.backward()

            optimizer.step()

    _, accuracy = evaluate(model, test_data, batch_size=trial.suggest_categorical('tesing_batch_size', [8, 16, 32, 64, 128]))

    return accuracy

study = optuna.load_study(study_name='val_accuracy-tuner', storage='sqlite:///optuna_study.db')
study.optimize(objective, n_trials=1)
params = study.best_params
with open('best_params.pkl', 'wb') as f:
    pickle.dump(params, f)