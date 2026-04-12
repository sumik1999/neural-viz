import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import csv
import re
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from collections import Counter

from models.text_models import create_text_model

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), '..')
MAX_SEQ_LEN = 64
MIN_WORD_FREQ = 5
PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
GENRE_MAP = {"Rock": 0, "Pop": 1, "Hip Hop": 2}
GENRE_NAMES = ["Rock", "Pop", "Hip Hop"]


def tokenize(text):
    text = text.lower().strip()
    text = re.sub(r'[^a-z0-9\s\']', ' ', text)
    return text.split()


class LyricDataset(Dataset):
    def __init__(self, csv_path, vocab, max_seq_len=MAX_SEQ_LEN):
        self.max_seq_len = max_seq_len
        self.unk_id = vocab.get(UNK_TOKEN, 1)
        self.pad_id = vocab.get(PAD_TOKEN, 0)
        self.data = []
        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                genre = row['Genre']
                if genre not in GENRE_MAP:
                    continue
                tokens = tokenize(row['Lyric'])
                ids = [vocab.get(t, self.unk_id) for t in tokens[:max_seq_len]]
                ids = ids[:max_seq_len]
                ids += [self.pad_id] * (max_seq_len - len(ids))
                self.data.append((ids, GENRE_MAP[genre]))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        ids, label = self.data[idx]
        return torch.tensor(ids, dtype=torch.long), torch.tensor(label, dtype=torch.long)


def build_vocab(csv_path, min_freq=MIN_WORD_FREQ):
    counter = Counter()
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            tokens = tokenize(row['Lyric'])
            counter.update(tokens)
    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    idx = 2
    for word, freq in counter.most_common():
        if freq >= min_freq:
            vocab[word] = idx
            idx += 1
    return vocab


def get_dataloaders(batch_size=128):
    train_path = os.path.join(DATA_DIR, 'lyric_genre_train.csv')
    val_path = os.path.join(DATA_DIR, 'lyric_genre_val.csv')
    test_path = os.path.join(DATA_DIR, 'lyric_genre_test.csv')

    vocab = build_vocab(train_path)
    train_ds = LyricDataset(train_path, vocab)
    val_ds = LyricDataset(val_path, vocab)
    test_ds = LyricDataset(test_path, vocab)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True, persistent_workers=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True, persistent_workers=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True, persistent_workers=True)

    return train_loader, val_loader, test_loader, len(vocab)


def _compute_stable_ranks(model, loader, device, n_layer):
    model.eval()
    all_layer_srs = [[] for _ in range(n_layer)]
    all_overall = []
    with torch.no_grad():
        for i, (texts, labels) in enumerate(loader):
            if i >= 3:
                break
            texts = texts.to(device)
            _, layer_srs = model(texts, compute_sr=True)
            if layer_srs:
                overall = sum(layer_srs) / len(layer_srs)
                all_overall.append(overall)
                for j, sr in enumerate(layer_srs):
                    if j < len(all_layer_srs):
                        all_layer_srs[j].append(sr)
    model.train()
    avg_overall = sum(all_overall) / len(all_overall) if all_overall else 0
    avg_layers = []
    for j in range(n_layer):
        vals = all_layer_srs[j]
        avg_layers.append(round(sum(vals) / len(vals), 6) if vals else 0)
    return avg_overall, avg_layers


def run_text_training(
    experiment_type,
    n_embd=512,
    n_head=8,
    n_layer=4,
    epochs=5,
    learning_rate=3e-4,
    batch_size=128,
):
    if torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
    print(f"[Text Training] Device: {device}, Experiment: {experiment_type}")

    train_loader, val_loader, test_loader, vocab_size = get_dataloaders(batch_size)

    model = create_text_model(
        experiment_type,
        vocab_size=vocab_size,
        n_embd=n_embd,
        n_head=n_head,
        n_layer=n_layer,
        max_seq_len=MAX_SEQ_LEN,
        num_classes=3,
    ).to(device)

    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01, fused=(device == "cuda"))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=learning_rate, epochs=epochs, steps_per_epoch=len(train_loader), pct_start=0.1)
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
    overall_sr_history = []
    per_layer_sr_history = [[] for _ in range(n_layer)]

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        train_correct = 0
        train_total = 0

        for texts, labels in train_loader:
            texts, labels = texts.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast('cuda', enabled=use_amp):
                outputs, _ = model(texts, compute_sr=False)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            epoch_loss += loss.item()
            preds = outputs.argmax(dim=1)
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)

        train_loss = epoch_loss / len(train_loader)
        train_acc = 100.0 * train_correct / train_total
        train_err = 100.0 - train_acc
        train_losses.append(train_loss)
        train_errors.append(round(train_err, 4))
        train_accuracies.append(round(train_acc, 4))

        avg_overall, avg_layers = _compute_stable_ranks(model, train_loader, device, n_layer)
        overall_sr_history.append(round(avg_overall, 6))
        for j in range(n_layer):
            per_layer_sr_history[j].append(avg_layers[j])

        model.eval()
        val_loss_sum = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for texts, labels in val_loader:
                texts, labels = texts.to(device, non_blocking=True), labels.to(device, non_blocking=True)
                with torch.amp.autocast('cuda', enabled=use_amp):
                    outputs, _ = model(texts, compute_sr=False)
                    loss = criterion(outputs, labels)
                val_loss_sum += loss.item()
                preds = outputs.argmax(dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        val_loss = val_loss_sum / len(val_loader)
        val_acc = 100.0 * val_correct / val_total
        val_err = 100.0 - val_acc
        val_losses.append(val_loss)
        val_errors.append(round(val_err, 4))
        val_accuracies.append(round(val_acc, 4))

        test_loss_sum = 0.0
        test_correct = 0
        test_total = 0
        with torch.no_grad():
            for texts, labels in test_loader:
                texts, labels = texts.to(device, non_blocking=True), labels.to(device, non_blocking=True)
                with torch.amp.autocast('cuda', enabled=use_amp):
                    outputs, _ = model(texts, compute_sr=False)
                    loss = criterion(outputs, labels)
                test_loss_sum += loss.item()
                preds = outputs.argmax(dim=1)
                test_correct += (preds == labels).sum().item()
                test_total += labels.size(0)

        test_loss = test_loss_sum / len(test_loader)
        test_acc = 100.0 * test_correct / test_total
        test_err = 100.0 - test_acc
        test_losses.append(test_loss)
        test_errors.append(round(test_err, 4))
        test_accuracies.append(round(test_acc, 4))

        print(
            f"Epoch {epoch+1}/{epochs} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}% | "
            f"Test Loss: {test_loss:.4f} Acc: {test_acc:.2f}%"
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

    return {
        "graph_data": graph_data,
        "final_metrics": final_metrics,
    }
