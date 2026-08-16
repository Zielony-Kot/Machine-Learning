import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import os
import random
import numpy as np

# funkcja gwarantująca potwarzalność wynikó
def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# model
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super(SimpleCNN, self).__init__()
        # wejście: 1 kanał, wyjście: 32 mapy cech, kernel 3 x 3 z paddingiem 1 (rozmiar 28x28)
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        #druga konwolucja, więcej filtrów
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        #zmniejszyć rozdzielczość o połowę, 28 x 28 ->14 x 14
        self.pool = nn.MaxPool2d(2, 2)
        #usunąć 25% neuronów, losowo, !overfitting
        self.dropout1 = nn.Dropout(0.25)
        #tensor 64X14X14 -> spłaszczyć -> 128 neuronó
        self.fc1 = nn.Linear(64*14*14, 128)
        #drugi dropuot
        self.dropout2 = nn.Dropout(0.5)
        #wyjście, 10 klas cyfry 0-9
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        # 1.konwolucja, aktywacja RELU
        x = F.relu(self.conv1(x))
        # 2.konwolucja + RELU
        x = F.relu(self.conv2(x))
        # pooling
        x = self.pool(x)
        # dropuot na cechach konwolucyjnych
        x = self.dropout1(x)
        # spłaszczenie tensora
        x = x.view(x.size(0), -1)
        #przejście przez połączenia, dropout, wyjście 10 wart.
        x = F.relu(self.fc1(x))
        x = self.dropout2(x)
        x = self.fc2(x)
        return x

# trening i ewaluacja
def train_epoch(model, device, train_loader, optimizer, criterion):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad() #zerowanie gradientow
        outputs = model(data) #dane przez sieć - przepuszczanie danych
        loss = criterion(outputs, target) #strata
        loss.backward()   # propagacja wsteczna
        optimizer.step() #aktualizacja wag

        running_loss += loss.item() * data.size(0)
        _, preds = outputs.max(1)
        correct += preds.eq(target).sum().item()
        total += data.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def eval_model(model, device, test_loader, criterion):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():    #"no grad" - oszczedzanie pamięci
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            outputs = model(data)
            loss = criterion(outputs, target)

            running_loss += loss.item() * data.size(0)
            _, preds = outputs.max(1)
            correct += preds.eq(target).sum().item()
            total += data.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def main():
    parser = argparse.ArgumentParser(description='Train a simple CNN on MNIST')
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--save-dir', type=str, default='./checkpoints')
    parser.add_argument('--no-cuda', action='store_true', help='disable CUDA')
    args = parser.parse_args()

    seed_everything(args.seed)

    use_cuda = torch.cuda.is_available() and (not args.no_cuda)
    device = torch.device('cuda' if use_cuda else 'cpu')
    print(f"Uruchamiam na urządzeniu: {device}")

    # transformacje - zamiana zdjecia na tensor, normalizacja
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    # wczytać MNIST
    train_set = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    test_set = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True if use_cuda else False)
    test_loader = DataLoader(test_set, batch_size=1000, shuffle=False, num_workers=2, pin_memory=True if use_cuda else False)

    # stworzenie modelu, straty, optymalizatora
    model = SimpleCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    if not os.path.exists(args.save_dir):
        os.makedirs(args.save_dir)

    best_test_acc = 0.0
    history = {'train_loss': [], 'train_acc': [], 'test_loss': [], 'test_acc': []}

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_epoch(model, device, train_loader, optimizer, criterion)
        test_loss, test_acc = eval_model(model, device, test_loader, criterion)

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_loss'].append(test_loss)
        history['test_acc'].append(test_acc)

        print(f"Epoka {epoch}/{args.epochs} — train_loss: {train_loss:.4f}, train_acc: {train_acc*100:.2f}% | test_loss: {test_loss:.4f}, test_acc: {test_acc*100:.2f}%")

        # ! najlepszy wynikz
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            save_path = os.path.join(args.save_dir, 'best_mnist_cnn.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'test_acc': test_acc,
            }, save_path)

    print(f"Najlepsza dokładność testowa: {best_test_acc*100:.2f}%")


if __name__ == '__main__':
    main()


