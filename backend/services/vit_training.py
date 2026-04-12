import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split

from models.vit_models import create_vit_model, grad_norm


CIFAR10_NORMALIZE = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
])

DATASET_CONFIGS = {
    "cifar10": {
        "cls": torchvision.datasets.CIFAR10,
        "transform": CIFAR10_NORMALIZE,
        "num_classes": 10,
        "img_size": 32,
    },
}


def get_dataloaders(dataset_name, batch_size=128):
    cfg = DATASET_CONFIGS[dataset_name]
    full_train = cfg["cls"](root="./data", train=True, download=True, transform=cfg["transform"])
    testset = cfg["cls"](root="./data", train=False, download=True, transform=cfg["transform"])

    train_size = int(0.9 * len(full_train))
    val_size = len(full_train) - train_size
    trainset, valset = random_split(full_train, [train_size, val_size])

    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True)
    valloader = DataLoader(valset, batch_size=batch_size, shuffle=False)
    testloader = DataLoader(testset, batch_size=batch_size, shuffle=False)

    return trainloader, valloader, testloader, cfg["num_classes"], cfg["img_size"]


def run_training(
    experiment_type,
    dataset="cifar10",
    n_embd=128,
    n_head=4,
    n_layer=6,
    epochs=5,
    learning_rate=3e-4,
    batch_size=128,
    patch_size=4,
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Training] Device: {device}, Experiment: {experiment_type}")

    trainloader, valloader, testloader, num_classes, img_size = get_dataloaders(dataset, batch_size)

    model = create_vit_model(
        experiment_type,
        n_embd=n_embd,
        n_head=n_head,
        n_layer=n_layer,
        patch_size=patch_size,
        num_classes=num_classes,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    train_losses = []
    val_losses = []
    test_losses = []
    train_errors = []
    val_errors = []
    test_errors = []
    train_accuracies = []
    val_accuracies = []
    test_accuracies = []
    grad_norms = []
    overall_sr_history = []
    per_layer_sr_history = [[] for _ in range(n_layer)]

    global_step = 0

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        train_correct = 0
        train_total = 0

        for imgs, labels in trainloader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()

            global_step += 1
            compute_sr = (global_step % 10 == 0)

            outputs, layer_srs = model(imgs, compute_sr=compute_sr)
            loss = criterion(outputs, labels)
            loss.backward()

            grad_norms.append(grad_norm(model))

            if compute_sr and layer_srs:
                overall_sr = sum(layer_srs) / len(layer_srs)
                overall_sr_history.append(overall_sr)
                for i, sr in enumerate(layer_srs):
                    if i < len(per_layer_sr_history):
                        per_layer_sr_history[i].append(sr)

            optimizer.step()
            epoch_loss += loss.item()

            preds = outputs.argmax(dim=1)
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)

        train_loss = epoch_loss / len(trainloader)
        train_acc = 100.0 * train_correct / train_total
        train_err = 100.0 - train_acc

        train_losses.append(train_loss)
        train_errors.append(round(train_err, 4))
        train_accuracies.append(round(train_acc, 4))

        model.eval()
        val_loss_sum = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for imgs, labels in valloader:
                imgs, labels = imgs.to(device), labels.to(device)
                outputs, _ = model(imgs, compute_sr=False)
                loss = criterion(outputs, labels)
                val_loss_sum += loss.item()
                preds = outputs.argmax(dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        val_loss = val_loss_sum / len(valloader)
        val_acc = 100.0 * val_correct / val_total
        val_err = 100.0 - val_acc

        val_losses.append(val_loss)
        val_errors.append(round(val_err, 4))
        val_accuracies.append(round(val_acc, 4))

        test_loss_sum = 0.0
        test_correct = 0
        test_total = 0

        with torch.no_grad():
            for imgs, labels in testloader:
                imgs, labels = imgs.to(device), labels.to(device)
                outputs, _ = model(imgs, compute_sr=False)
                loss = criterion(outputs, labels)
                test_loss_sum += loss.item()
                preds = outputs.argmax(dim=1)
                test_correct += (preds == labels).sum().item()
                test_total += labels.size(0)

        test_loss = test_loss_sum / len(testloader)
        test_acc = 100.0 * test_correct / test_total
        test_err = 100.0 - test_acc

        test_losses.append(test_loss)
        test_errors.append(round(test_err, 4))
        test_accuracies.append(round(test_acc, 4))

        print(
            f"Epoch {epoch+1}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | Train Err: {train_err:.2f}% | "
            f"Val Loss: {val_loss:.4f} | Val Err: {val_err:.2f}% | "
            f"Test Loss: {test_loss:.4f} | Test Err: {test_err:.2f}%"
        )

    graph_data = {
        "error_graph": {
            "epochs": list(range(1, epochs + 1)),
            "train_errors": train_errors,
            "val_errors": val_errors,
            "test_errors": test_errors,
        },
        "accuracy_graph": {
            "epochs": list(range(1, epochs + 1)),
            "train_accuracies": train_accuracies,
            "val_accuracies": val_accuracies,
            "test_accuracies": test_accuracies,
        },
        "stable_rank_per_layer": {
            "steps": list(range(len(per_layer_sr_history[0]) if per_layer_sr_history[0] else 0)),
            "layers": {
                f"layer_{i}": per_layer_sr_history[i] for i in range(n_layer)
            },
        },
        "stable_rank_over_epochs": {
            "steps": list(range(len(overall_sr_history))),
            "values": [round(v, 6) for v in overall_sr_history],
        },
    }

    final_metrics = {
        "train_loss": round(train_losses[-1], 6) if train_losses else None,
        "val_loss": round(val_losses[-1], 6) if val_losses else None,
        "test_loss": round(test_losses[-1], 6) if test_losses else None,
        "train_error": train_errors[-1] if train_errors else None,
        "val_error": val_errors[-1] if val_errors else None,
        "test_error": test_errors[-1] if test_errors else None,
        "train_accuracy": train_accuracies[-1] if train_accuracies else None,
        "val_accuracy": val_accuracies[-1] if val_accuracies else None,
        "test_accuracy": test_accuracies[-1] if test_accuracies else None,
    }

    weights = {}
    for name, param in model.named_parameters():
        weights[name] = param.detach().cpu().numpy().tolist()

    return {
        "graph_data": graph_data,
        "final_metrics": final_metrics,
        "weights": weights,
    }
