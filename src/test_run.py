import torch
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from train import train_model


def test_run():
    print("Starting dry run...")
    device = torch.device("cpu")  # Use CPU for quick test
    if torch.cuda.is_available():
        device = torch.device("cuda")

    # Very small run
    csv_path = "data/matched_events_all_6m.csv"

    try:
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
            data_fraction=0.01,
            set_size=5,
            num_epochs=1,
            batch_size=16,
            device=device,
            csv_path=csv_path,
        )
        print(f"Dry run successful!")
        print(
            f"Train - Loss: {train_loss:.4f}, Acc: {train_acc:.4f}, Prec: {train_prec:.4f}, Rec: {train_rec:.4f}"
        )
        print(
            f"Val   - Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, Prec: {val_prec:.4f}, Rec: {val_rec:.4f}"
        )
    except Exception as e:
        print(f"Dry run failed: {e}")
        raise e


if __name__ == "__main__":
    test_run()
