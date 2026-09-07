from abc import ABC, abstractmethod
import copy
import numpy as np
import os
from sklearn import svm
import torch
import torch.nn as nn
import torch.optim as optim
from typing_extensions import override

from src.data_loading import get_torch_dataset, get_torch_dataloader
from src.early_stopping import EarlyStopping
from src.hparams import DNNHparams, SVMHparams
from src.utils import numpy_to_tensor, tensor_to_numpy


# INTERFACES
class Model(ABC):
    @abstractmethod
    def fit(self, X, y, X_val=None, y_val=None, verbose=True):
        pass

    @abstractmethod
    def predict(self, X):
        pass


# MODELS
class SVM(Model):
    def __init__(self, hparams: SVMHparams):
        self.C = hparams.C
        self.kernel = hparams.kernel
        self.gamma = hparams.gamma
        self.clf = svm.SVC(
            C=self.C, 
            kernel=self.kernel, 
            gamma=self.gamma
        )

    @override
    def fit(self, X, y, X_val=None, y_val=None, verbose=True):
        self.clf.fit(X, y)
        if X_val is not None and y_val is not None:
            y_pred_val = self.predict(X_val)
            print("\n========== VAL EVAL ==========")
            evaluate(y_pred_val, y_val)
        return self

    @override
    def predict(self, X):
        return self.clf.predict(X)


class MLP(nn.Module):
    def __init__(self, dropout):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(24960, 64)
        self.fc2 = nn.Linear(64, 16)
        self.fc3 = nn.Linear(16, 1)
        self.ReLU = nn.functional.relu
        self.dropout = nn.Dropout(p=dropout)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.fc1(x)
        x = self.ReLU(x)
        x = self.dropout(x)
 
        x = self.fc2(x)
        x = self.ReLU(x)
        x = self.dropout(x)
 
        x = self.fc3(x)
        x = self.sigmoid(x)
        return x


class CNN(nn.Module):
    def __init__(self, dropout):
        super().__init__()
        self.dropout = dropout

        self.features = nn.Sequential(
            # (1, 513, 781) -> (4, 256, 390)
            nn.Conv2d(1, 4, kernel_size=5, padding=2),
            nn.BatchNorm2d(4),
            nn.ReLU(),
            nn.MaxPool2d((2, 2)),

            # (4, 256, 390) -> (8, 128, 195)
            nn.Conv2d(4, 8, kernel_size=5, padding=2),
            nn.BatchNorm2d(8),
            nn.ReLU(),
            nn.MaxPool2d((2, 2)),

            # (8, 128, 195) -> (16, 64, 97)
            nn.Conv2d(8, 16, kernel_size=5, padding=2),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d((2, 2)),

            # (16, 64, 97) -> (32, 32, 48)
            nn.Conv2d(16, 32, kernel_size=5, padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d((2, 2)),

            # (32, 32, 48) -> (64, 16, 48)
            nn.Conv2d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d((2, 1)),

            # (64, 16, 48) -> (64, 8, 48)
            nn.Conv2d(64, 64, kernel_size=5, padding=2),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d((2, 1)),

            # (64, 8, 48) -> (64, 4, 24)
            nn.Conv2d(64, 64, kernel_size=5, padding=2),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d((2, 2)),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 24, 128),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(128, 1),
            nn.Sigmoid()

        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


# TRAINABLE MODEL ABSTRACT CLASS
class TrainableBinaryClassifier(Model):
    def __init__(self, architecture: nn.Module, hparams: DNNHparams):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.batch_size = hparams.batch_size
        self.dropout = hparams.dropout
        self.shuffle = hparams.shuffle
        self.learning_rate = hparams.learning_rate
        self.weight_decay = hparams.weight_decay
        self.patience = hparams.patience
        self.min_delta = hparams.min_delta
        self.num_epochs = hparams.num_epochs
        self.log_interval = hparams.log_interval

        self.network = architecture(dropout=self.dropout)
        self.network.to(self.device)

        self.criterion = nn.BCELoss(reduction="mean")
        self.optimizer = optim.Adam(
            list(self.network.parameters()), 
            lr=self.learning_rate,
            weight_decay=self.weight_decay
        )
        self.early_stop = EarlyStopping(self.patience, self.min_delta)

    @override
    def fit(self, X, y, X_val=None, y_val=None, verbose=True):
        X = numpy_to_tensor(X)
        y = numpy_to_tensor(y)
        dataloader = get_torch_dataloader(X, y, self.batch_size, self.shuffle)
        if X_val is not None and y_val is not None:
            X_val = numpy_to_tensor(X_val)
            y_val = numpy_to_tensor(y_val)
            val_dataloader = get_torch_dataloader(X_val, y_val, self.batch_size, shuffle=False)
        else:
            val_dataloader = None
        return self.train(dataloader, val_dataloader, verbose)

    @override
    @torch.no_grad()
    def predict(self, X):
        self.network.eval()
        X = numpy_to_tensor(X)
        y = torch.ones(len(X))
        dataloader = get_torch_dataloader(X, y, self.batch_size, shuffle=False)
        preds = []
        for data, _ in dataloader:
            data = data.to(self.device)
            output = self.network(data)
            result = torch.round(output)
            preds.extend(tensor_to_numpy(result, squeeze=False))
        return np.array(preds)

    def train(self, train_dataloader, val_dataloader=None, verbose=True):
        if verbose:
            print("Training...")

        train_losses = []
        train_accs = []
        val_losses = []
        val_accs = []

        for epoch in range(self.num_epochs):
            train_loss, train_acc = self.train_epoch(train_dataloader, epoch, verbose)
            train_losses.append(train_loss)
            train_accs.append(train_acc)

            if val_dataloader:
                val_loss, val_accuracy = self.test_epoch(val_dataloader, verbose)
                val_losses.append(val_loss)
                val_accs.append(val_accuracy)

                stop = self.early_stop(val_loss, self.network, verbose)
                if stop:
                    if verbose:
                        print(
                            f"\nEarly stopped in epoch {epoch + 1 - self.early_stop.patience}"
                            f" with best val loss {self.early_stop.best_loss:.4f}."
                        )
                    self.network.load_state_dict(self.early_stop.best_params)
                    break

        return train_losses, train_accs, val_losses, val_accs

    def train_epoch(self, train_loader, epoch, verbose=True):
        self.network.train()
        num_samples = len(train_loader.dataset)
        num_batches = len(train_loader)
        num_correct = 0
        total_loss = 0
        for batch_idx, (data, target) in enumerate(train_loader):
            data = data.to(self.device)
            target = target.to(self.device)
            target = target.view(-1, 1) # reshape to (batch_size, 1)
            
            self.optimizer.zero_grad() # Set network gradients to 0
            output = self.network(data) # Forward
            loss = self.criterion(output, target) # Compute loss
            loss.backward() # Compute backpropagation
            self.optimizer.step() # Update parameters of the network

            # Compute metrics and print
            num_correct += self.count_correct(output, target)
            loss_value = loss.item()
            total_loss += loss_value
            if batch_idx % self.log_interval == 0 and verbose:
                num_processed_samples = batch_idx * len(data)
                print(
                    f"Train Epoch: {epoch + 1}/{self.num_epochs}: " 
                    f"[{num_processed_samples}/{num_samples}"
                    f" ({100. * batch_idx / num_batches:.0f}%)]"
                    f"\tLoss: {loss_value:.6f}"
                )

        accuracy = 100. * num_correct / num_samples
        return total_loss / num_batches, accuracy

    @torch.no_grad() # decorator: avoid computing gradients
    def test_epoch(self, test_loader, verbose=True):
        self.network.eval()
        num_samples = len(test_loader.dataset)
        num_batches = len(test_loader)
        loss = 0
        num_correct = 0
        for data, target in test_loader:
            data = data.to(self.device)
            target = target.to(self.device)
            target = target.view(-1, 1)

            output = self.network(data)
            loss += self.criterion(output, target)
            num_correct += self.count_correct(output, target)

        # Average accuracy across all correct predictions batches now
        loss_value = loss.item()
        avg_loss = loss_value / num_batches
        accuracy = 100. * num_correct / num_samples
        if verbose:
            print(
                f"\nTest set: Average loss: {avg_loss:.4f}, "
                f"Accuracy: {num_correct}/{num_samples} ({accuracy:.0f}%)\n"
            )

        return avg_loss, accuracy

    def count_correct(self, outputs, targets):
        assert outputs.shape == targets.shape, f"{outputs.shape} vs {targets.shape}"
        return ((outputs > 0.5) == (targets > 0.5)).sum().item()

    def get_nn_nparams(self):
        return sum([torch.numel(p) for p in list(self.network.parameters())])

    def __str__(self):
        return str(self.network)