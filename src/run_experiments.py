import torch
import pandas as pd
import os
import sys
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from train import train_model


def run_experiments():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    csv_path = "data/matched_events_all_no_dup.csv"
    base_data_fraction = 1.0
    oversample_factor = 3
    num_epochs = 20
    batch_size = 128
    set_size = 5

    output_file = "experiment_results_attention_ablation.csv"

    def save_result(res_dict):
        df_new = pd.DataFrame([res_dict])
        if not os.path.exists(output_file):
            df_new.to_csv(output_file, index=False)
        else:
            df_new.to_csv(output_file, mode="a", header=False, index=False)
        print(f"Saved result: {res_dict}")

    print("\n" + "=" * 50)
    print("EXPERIMENT: ATTENTION ABLATION (set_size=5)")
    print("=" * 50)

    configs = [
        {
            "use_self_attn": False,
            "pooling_type": "max",
            "label": "No Self-Attn + Max Pool",
        },
        {
            "use_self_attn": False,
            "pooling_type": "attention",
            "label": "No Self-Attn + Attn Pool",
        },
        {"use_self_attn": True, "pooling_type": "max", "label": "Self-Attn + Max Pool"},
        {
            "use_self_attn": True,
            "pooling_type": "attention",
            "label": "Self-Attn + Attn Pool",
        },
    ]

    all_histories = {}
    results = []

    for cfg in configs:
        exp_name = f"attn_ablation_{cfg['label'].replace(' ', '_').replace('+', '_')}"
        print(f"\nRunning: {cfg['label']}")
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
                data_fraction=base_data_fraction,
                set_size=set_size,
                num_epochs=num_epochs,
                batch_size=batch_size,
                device=device,
                csv_path=csv_path,
                oversample_factor=oversample_factor,
                exp_name=exp_name,
                use_self_attn=cfg["use_self_attn"],
                pooling_type=cfg["pooling_type"],
            )
            res = {
                "experiment": "attention_ablation",
                "set_size": set_size,
                "use_self_attn": cfg["use_self_attn"],
                "pooling_type": cfg["pooling_type"],
                "label": cfg["label"],
                "train_loss": train_loss,
                "train_acc": train_acc,
                "train_precision": train_prec,
                "train_recall": train_rec,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "val_precision": val_prec,
                "val_recall": val_rec,
            }
            results.append(res)
            save_result(res)
            all_histories[cfg["label"]] = history

        except Exception as e:
            print(f"Error running {cfg['label']}: {e}")

    print("\n" + "=" * 50)
    print("GENERATING COMPARISON PLOT")
    print("=" * 50)

    epochs = range(1, num_epochs + 1)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    for idx, (label, history) in enumerate(all_histories.items()):
        color = colors[idx]

        axes[0, 0].plot(
            epochs, history["train_loss"], "-", color=color, label=label, linewidth=2
        )
        axes[0, 1].plot(
            epochs, history["val_loss"], "-", color=color, label=label, linewidth=2
        )
        axes[1, 0].plot(
            epochs, history["train_acc"], "-", color=color, label=label, linewidth=2
        )
        axes[1, 1].plot(
            epochs, history["val_acc"], "-", color=color, label=label, linewidth=2
        )

    axes[0, 0].set_title("Training Loss")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].set_title("Validation Loss")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Loss")
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].set_title("Training Accuracy")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Accuracy")
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].set_title("Validation Accuracy")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("Accuracy")
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].grid(True, alpha=0.3)

    plt.suptitle(
        "Attention Ablation Comparison (set_size=5)", fontsize=14, fontweight="bold"
    )
    plt.tight_layout()

    save_path = "plots/comparison_attention_ablation.png"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Comparison plot saved to {save_path}")

    print(f"\nExperiments completed. Results saved to {output_file}")


if __name__ == "__main__":
    run_experiments()
