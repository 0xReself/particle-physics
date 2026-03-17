import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from dataset import EventSetDataset
from model import DeepSets
import time
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

os.environ["HSA_OVERRIDE_GFX_VERSION"] = "11.0.0"


def train_one_epoch(model, loader, criterion, optimizer, scheduler, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for features, labels in loader:
        features, labels = features.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(features)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        scheduler.step()

        total_loss += loss.item() * features.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for features, labels in loader:
            features, labels = features.to(device), labels.to(device)

            outputs = model(features)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * features.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total


def get_all_preds(model, loader, device):
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for features, labels in loader:
            features, labels = features.to(device), labels.to(device)
            outputs = model(features)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    return all_preds, all_labels


def calculate_metrics(preds, labels, num_classes):
    """
    Calculates weighted precision and recall using PyTorch.
    """
    preds = torch.tensor(preds)
    labels = torch.tensor(labels)

    precision_sum = 0.0
    recall_sum = 0.0
    total_samples = len(labels)

    for c in range(num_classes):
        # Create binary masks for the current class
        p_mask = preds == c
        l_mask = labels == c

        tp = (p_mask & l_mask).sum().item()
        fp = (p_mask & (~l_mask)).sum().item()
        fn = ((~p_mask) & l_mask).sum().item()

        support = l_mask.sum().item()

        if support == 0:
            continue

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        precision_sum += precision * support
        recall_sum += recall * support

    weighted_precision = precision_sum / total_samples
    weighted_recall = recall_sum / total_samples

    return weighted_precision, weighted_recall


def plot_training_history(history, exp_name):
    """Plot training and validation loss and accuracy over epochs."""
    save_path = f"plots/history_{exp_name}.png"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

    # Loss plot
    ax1.plot(epochs, history["train_loss"], "b-", label="Train Loss", linewidth=2)
    ax1.plot(epochs, history["val_loss"], "r-", label="Val Loss", linewidth=2)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Training and Validation Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Accuracy plot
    ax2.plot(epochs, history["train_acc"], "b-", label="Train Acc", linewidth=2)
    ax2.plot(epochs, history["val_acc"], "r-", label="Val Acc", linewidth=2)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Training and Validation Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Training history plot saved to {save_path}")


def plot_confusion_matrix(preds, labels, num_classes, exp_name):
    cm = confusion_matrix(labels, preds, labels=range(num_classes))
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title(f"Confusion Matrix ({exp_name})")
    save_path = f"plots/cm_{exp_name}.png"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Confusion matrix plot saved to {save_path}")


def train_model(
    data_fraction,
    set_size,
    num_epochs,
    batch_size,
    device,
    csv_path,
    oversample_factor=5,
    exp_name="default",
    use_self_attn=True,
    pooling_type="attention",
):
    print(
        f"Starting training for {exp_name} with data_fraction={data_fraction}, set_size={set_size}, oversample={oversample_factor}, use_self_attn={use_self_attn}, pooling_type={pooling_type}"
    )

    # Datasets
    train_dataset = EventSetDataset(
        csv_path,
        set_size=set_size,
        split="train",
        data_fraction=data_fraction,
        oversample_factor=oversample_factor,
    )
    val_dataset = EventSetDataset(
        csv_path,
        set_size=set_size,
        split="val",
        data_fraction=data_fraction,
        oversample_factor=oversample_factor,
    )

    print(f"Train dataset size (steps): {len(train_dataset)}")
    print(f"Val dataset size (steps): {len(val_dataset)}")
    print(f"Classes: {train_dataset.num_classes} ({train_dataset.labels})")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # Model Setup
    num_features = len(train_dataset.feature_cols)
    num_classes = train_dataset.num_classes

    model = DeepSets(
        input_dim=num_features,
        hidden_dim=128,
        output_dim=num_classes,
        dropout=0.4,
        num_attention_layers=3,
        phi_layers=2,
        rho_layers=1,
        use_self_attn=use_self_attn,
        pooling_type=pooling_type,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    # OneCycleLR scheduler
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=1e-3, steps_per_epoch=len(train_loader), epochs=num_epochs
    )

    print("-" * 60)
    print(
        f"{'Epoch':<10} | {'Train Loss':<12} | {'Train Acc':<12} | {'Val Loss':<12} | {'Val Acc':<12}"
    )
    print("-" * 60)

    start_time = time.time()

    # History tracking
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    train_loss = 0.0
    train_acc = 0.0
    final_val_loss = 0.0
    final_val_acc = 0.0

    for epoch in range(num_epochs):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler, device
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        # Track history
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"{epoch + 1:<10} | {train_loss:<12.4f} | {train_acc:<12.4f} | {val_loss:<12.4f} | {val_acc:<12.4f}"
        )

        final_val_loss = val_loss
        final_val_acc = val_acc

    # Plot training history
    plot_training_history(history, exp_name)

    # Calculate Validation Precision and Recall
    val_preds, val_labels = get_all_preds(model, val_loader, device)
    val_precision, val_recall = calculate_metrics(val_preds, val_labels, num_classes)

    # Plot confusion matrix
    plot_confusion_matrix(val_preds, val_labels, num_classes, exp_name)

    # Save model
    os.makedirs("models", exist_ok=True)
    model_path = f"models/model_{exp_name}.pt"
    torch.save(model.state_dict(), model_path)
    print(f"Model saved to {model_path}")

    # Calculate Training Precision and Recall (requires full pass)
    print("Calculating training metrics...")
    train_preds, train_labels = get_all_preds(model, train_loader, device)
    train_precision, train_recall = calculate_metrics(
        train_preds, train_labels, num_classes
    )

    return (
        train_loss,
        train_acc,
        train_precision,
        train_recall,
        final_val_loss,
        final_val_acc,
        val_precision,
        val_recall,
        history,
    )


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"Device name: {torch.cuda.get_device_name(0)}")

    csv_path = "data/matched_events_all_no_dup.csv"
    set_size = 25
    batch_size = 128
    num_epochs = 50
    data_fraction = 1.0  # Default

    (
        train_loss,
        train_acc,
        train_prec,
        train_rec,
        val_loss,
        val_acc,
        val_prec,
        val_rec,
        history,
    ) = train_model(
        data_fraction,
        set_size,
        num_epochs,
        batch_size,
        device,
        csv_path,
        oversample_factor=5,
        exp_name="main_run",
    )
    print(f"Final Result:")
    print(
        f"Train - Loss: {train_loss:.4f}, Acc: {train_acc:.4f}, Prec: {train_prec:.4f}, Rec: {train_rec:.4f}"
    )
    print(
        f"Val   - Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, Prec: {val_prec:.4f}, Rec: {val_rec:.4f}"
    )

    # Note: Confusion matrix generation was in main, if we need it we can add it back or make it optional in train_model.
    # For the experiments, we just need the metrics.
    # If the user wants the confusion matrix for the single run, we might need to adjust.
    # But sticking to the plan of refactoring.


if __name__ == "__main__":
    main()
