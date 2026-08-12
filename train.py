import torch
import torch.nn as nn
import torch.optim as optim
from model import *
from load_data import train_data, test_data
from torch.utils.data import DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
best_model = CNNModel(n_channels=1).to(device=device)

def train(model, train_data, epochs=10, eta=0.001, batch_size=32, validation_data=test_data):
    optimizer = optim.NAdam(model.parameters(), lr=eta)
    criterion = nn.CrossEntropyLoss()

    train_dataset = CustomDataset(train_data.data, train_data.targets)
    validation_dataset = CustomDataset(validation_data.data, validation_data.targets)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    validation_loader = DataLoader(validation_dataset, batch_size=batch_size, shuffle=False)

    for epoch in range(epochs):
        model.train()

        mean_loss = 0
        correct = 0
        total = 0

        for batch_features, batch_labels in train_loader:
            batch_features = batch_features.to(device)
            batch_labels = batch_labels.to(device)

            logits = model(batch_features)
            y_pred = torch.argmax(logits, dim=1)

            loss = criterion(logits, batch_labels)
            mean_loss += loss.item() * batch_features.size(0)
            correct += (y_pred==batch_labels).sum().float().item()
            total += len(batch_labels)

            optimizer.zero_grad()
            loss.backward()

            optimizer.step()

        mean_loss /= total
        mean_accuracy = correct/total

        val_loss = 0
        correct = 0
        total = 0

        model.eval()

        for batch_features, batch_labels in validation_loader:
            batch_features = batch_features.to(device)
            batch_labels = batch_labels.to(device)

            logits = model(batch_features)
            y_pred = torch.argmax(logits, dim=1)

            loss = criterion(logits, batch_labels)
            val_loss += loss.item()*batch_features.size(0)
            correct += (y_pred==batch_labels).sum().float().item()
            total += len(batch_labels)

        val_loss /= total
        val_accuracy = correct/total

        print(f"Epochs [{epoch+1}/{epochs}] | Loss: {mean_loss:.4f} | Accuracy: {mean_accuracy*100:.2f}%")

train(best_model, train_data, epochs=10, eta=params['lr'], batch_size=params['batch_size'], validation_data=test_data)
torch.save(best_model.state_dict(), 'best_model.pth')