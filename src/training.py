import pandas as pd
import torch
from sklearn.metrics import roc_auc_score,confusion_matrix

def train_one_epoch(model, loader, criterion, optimizer, device):
    """Train for one epoch and return the average loss."""
    model.train()
    total_loss = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs,labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(images)

    return total_loss / len(loader.dataset)

def evaluate(model, loader, criterion, device):
    """Return the average loss, the true labels and the malignant probabilities."""
    model.eval()
    total_loss = 0
    all_labels, all_probs = [], []

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * len(images)

            probs = torch.softmax(outputs, dim=1)[:, 1]
            all_labels.extend(labels.tolist())
            all_probs.extend(probs.tolist())

    return total_loss / len(loader.dataset), all_labels, all_probs

def fit(model, train_loader, validation_loader, criterion, optimizer, device, epochs, save_path, patience = 10):
    """Train the model, save the version with the best validation AUC
    and stop early when it no longer improves."""
    history = []
    best_auc = 0
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_labels, val_probs = evaluate(model, validation_loader, criterion, device)
        val_auc = roc_auc_score(val_labels, val_probs)

        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_auc": val_auc})
        print(f"Epoch {epoch}: train loss {train_loss:.3f}, val loss {val_loss:.3f}, val AUC {val_auc:.3f}")

        if val_auc > best_auc:
            best_auc = val_auc
            epochs_without_improvement = 0
            torch.save(model.state_dict(), save_path)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"Early stopping at epoch {epoch}")
                break
        if epoch == epochs:
            print("Reached maximum epoch")

    return pd.DataFrame(history)



def get_metrics(labels, probs, threshold=0.5):
    """Return AUC, sensitivity, specificity and accuracy."""
    preds = [1 if p >= threshold else 0 for p in probs]
    tn, fp, fn, tp = confusion_matrix(labels, preds).ravel()
    return {
        "AUC": roc_auc_score(labels, probs),
        "sensitivity": tp / (tp + fn),
        "specificity": tn / (tn + fp),
        "accuracy": (tp + tn) / len(labels),
    }
