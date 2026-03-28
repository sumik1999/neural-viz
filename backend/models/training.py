import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from typing import Dict, List, Optional
from enum import Enum


class AttentionType(Enum):
    VANILLA = "vanilla"
    RESIDUAL = "residual"


class VanillaAttentionBlock(nn.Module):
    def __init__(self, in_channels, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.attention = nn.MultiheadAttention(in_channels, num_heads, batch_first=True)
        self.fc = nn.Linear(in_channels, in_channels)

    def forward(self, x):
        attn_out, _ = self.attention(x, x, x)
        ff_out = self.fc(attn_out)
        return ff_out


class ResidualAttentionBlock(nn.Module):
    def __init__(self, in_channels, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.attention = nn.MultiheadAttention(in_channels, num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(in_channels)
        self.norm2 = nn.LayerNorm(in_channels)
        self.fc1 = nn.Linear(in_channels, in_channels * 4)
        self.fc2 = nn.Linear(in_channels * 4, in_channels)
        self.activation = nn.GELU()

    def forward(self, x):
        attn_out, _ = self.attention(x, x, x)
        x = self.norm1(x + attn_out)
        ff = self.fc2(self.activation(self.fc1(x)))
        return self.norm2(x + ff)


class VanillaAttentionCNN(nn.Module):
    def __init__(self, num_attention_layers=3, dataset="cifar10", num_heads=4):
        super().__init__()
        self.num_attention_layers = num_attention_layers
        
        if dataset.lower() == "mnist":
            in_channels = 1
            num_classes = 10
            self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
            self.feature_size = 32 * 7 * 7
        else:
            in_channels = 3
            num_classes = 10
            self.conv1 = nn.Conv2d(3, 64, 3, padding=1)
            self.feature_size = 64 * 8 * 8
        
        self.bn1 = nn.BatchNorm2d(32 if dataset.lower() == "mnist" else 64)
        self.pool = nn.MaxPool2d(2, 2)
        
        self.conv2 = nn.Conv2d(32 if dataset.lower() == "mnist" else 64, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        
        hidden_dim = 128
        self.attention_layers = nn.ModuleList([
            VanillaAttentionBlock(hidden_dim, num_heads) for _ in range(num_attention_layers)
        ])
        
        self.fc_in = nn.Linear(self.feature_size, hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        x = self.pool(torch.relu(self.bn1(self.conv1(x))))
        x = self.pool(torch.relu(self.bn2(self.conv2(x))))
        
        x = x.view(x.size(0), -1)
        x = self.fc_in(x)
        x = x.unsqueeze(1)
        
        for attn_layer in self.attention_layers:
            x = attn_layer(x)
        
        x = x.squeeze(1)
        return self.fc_out(x)
    
    def get_weights(self) -> Dict[str, np.ndarray]:
        weights = {}
        for name, param in self.named_parameters():
            weights[name] = param.detach().cpu().numpy()
        return weights


class ResidualAttentionCNN(nn.Module):
    def __init__(self, num_attention_layers=3, dataset="cifar10", num_heads=4):
        super().__init__()
        self.num_attention_layers = num_attention_layers
        
        if dataset.lower() == "mnist":
            in_channels = 1
            num_classes = 10
            self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
            self.feature_size = 32 * 7 * 7
        else:
            in_channels = 3
            num_classes = 10
            self.conv1 = nn.Conv2d(3, 64, 3, padding=1)
            self.feature_size = 64 * 8 * 8
        
        self.bn1 = nn.BatchNorm2d(32 if dataset.lower() == "mnist" else 64)
        self.pool = nn.MaxPool2d(2, 2)
        
        self.conv2 = nn.Conv2d(32 if dataset.lower() == "mnist" else 64, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        
        hidden_dim = 128
        self.attention_layers = nn.ModuleList([
            ResidualAttentionBlock(hidden_dim, num_heads) for _ in range(num_attention_layers)
        ])
        
        self.fc_in = nn.Linear(self.feature_size, hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        x = self.pool(torch.relu(self.bn1(self.conv1(x))))
        x = self.pool(torch.relu(self.bn2(self.conv2(x))))
        
        x = x.view(x.size(0), -1)
        x = self.fc_in(x)
        x = x.unsqueeze(1)
        
        for attn_layer in self.attention_layers:
            x = attn_layer(x)
        
        x = x.squeeze(1)
        return self.fc_out(x)
    
    def get_weights(self) -> Dict[str, np.ndarray]:
        weights = {}
        for name, param in self.named_parameters():
            weights[name] = param.detach().cpu().numpy()
        return weights


def create_model(
    attention_type: AttentionType,
    num_layers: int = 3,
    dataset: str = "cifar10",
    num_heads: int = 4
) -> nn.Module:
    if attention_type == AttentionType.VANILLA:
        return VanillaAttentionCNN(num_attention_layers=num_layers, dataset=dataset, num_heads=num_heads)
    else:
        return ResidualAttentionCNN(num_attention_layers=num_layers, dataset=dataset, num_heads=num_heads)


def train_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: str
) -> Dict[str, float]:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for inputs, targets in train_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
    
    return {
        "loss": running_loss / len(train_loader),
        "accuracy": 100.0 * correct / total
    }


def evaluate(
    model: nn.Module,
    test_loader: DataLoader,
    criterion: nn.Module,
    device: str
) -> Dict[str, float]:
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    
    return {
        "loss": running_loss / len(test_loader),
        "accuracy": 100.0 * correct / total
    }


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: Optional[DataLoader],
    epochs: int,
    learning_rate: float = 0.001,
    device: str = "cpu",
    weight_decay: float = 0.0
) -> Dict[str, List[float]]:
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": []
    }
    
    for epoch in range(epochs):
        train_metrics = train_epoch(model, train_loader, criterion, optimizer, device)
        scheduler.step()
        
        history["train_loss"].append(train_metrics["loss"])
        history["train_acc"].append(train_metrics["accuracy"])
        
        if test_loader is not None:
            val_metrics = evaluate(model, test_loader, criterion, device)
            history["val_loss"].append(val_metrics["loss"])
            history["val_acc"].append(val_metrics["accuracy"])
            
            print(f"Epoch {epoch+1}/{epochs} - "
                  f"Train Loss: {train_metrics['loss']:.4f}, Train Acc: {train_metrics['accuracy']:.2f}% - "
                  f"Val Loss: {val_metrics['loss']:.4f}, Val Acc: {val_metrics['accuracy']:.2f}%")
        else:
            print(f"Epoch {epoch+1}/{epochs} - "
                  f"Train Loss: {train_metrics['loss']:.4f}, Train Acc: {train_metrics['accuracy']:.2f}%")
    
    return history
