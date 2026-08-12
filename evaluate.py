import torch
from load_data import test_data
from torch.utils.data import DataLoader
from model import *

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def load_model():
    model = CNNModel(1).to(device=device)
    model.load_state_dict(torch.load('best_model.pth', map_location=device))
    model.eval()
    return model

def evaluate(model, test_data, batch_size=32):
    model.eval()

    criterion = nn.CrossEntropyLoss()
    test_dataset = CustomDataset(test_data.data, test_data.targets)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=True)

    mean_loss = 0
    correct = 0
    total = 0
    for batch_features, batch_labels in test_loader:
        batch_features = batch_features.to(device)
        batch_labels = batch_labels.to(device)

        logits = model(batch_features)
        y_pred = torch.argmax(logits, dim=1)

        loss = criterion(logits, batch_labels)
        mean_loss += loss.item() * batch_features.size(0)
        correct += (y_pred==batch_labels).sum().float().item()
        total += len(batch_labels)

    mean_loss /= total
    mean_accuracy = correct/total
    return mean_loss, mean_accuracy

best_model = load_model()
loss, accuracy = evaluate(best_model, test_data)

if __name__ == "__main__":
    print(f"Loss: {loss:.4f} | Accuracy: {accuracy*100:.2f}%")