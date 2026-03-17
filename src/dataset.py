import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np


class EventSetDataset(Dataset):
    def __init__(
        self,
        csv_file,
        set_size,
        split="train",
        split_ratio=0.8,
        transform=None,
        data_fraction=1.0,
        oversample_factor=5,
    ):
        """
        Args:
            csv_file (string): Path to the csv file with annotations.
            set_size (int): Number of events to include in one input set.
            split (string): 'train' or 'val'.
            split_ratio (float): Ratio of training data.
            transform (callable, optional): Optional transform to be applied.
            data_fraction (float): Fraction of data to use.
            oversample_factor (int): Factor by which to oversample cvv==1.0 events.
        """
        self.split = split
        self.df = pd.read_csv(csv_file)

        # Create binary label: 1 if cvv == 1.0 else 0
        self.df["binary_label"] = (self.df["cvv"] == 1.0).astype(int)

        # Perform stratified training/validation split first to avoid data leakage
        all_indices = self.df.groupby("binary_label").groups
        self.split_indices = []

        rng_split = np.random.default_rng(seed=42)

        for label, indices in all_indices.items():
            indices = np.array(indices)
            rng_split.shuffle(indices)

            split_idx = int(len(indices) * split_ratio)
            if self.split == "train":
                self.split_indices.extend(indices[:split_idx])
            else:
                self.split_indices.extend(indices[split_idx:])

        # Filter the dataframe to only include indices for the current split
        self.df = self.df.loc[self.split_indices].reset_index(drop=True)

        # Handle balancing (oversampling minority class and undersampling majority class)
        df_minority = self.df[self.df["binary_label"] == 1]
        df_majority = self.df[self.df["binary_label"] == 0]

        n_minority = len(df_minority)
        
        # Subsample data if fraction < 1.0
        if data_fraction < 1.0:
            n_minority_sampled = int(n_minority * data_fraction)
            if n_minority_sampled > 0:
                df_minority = df_minority.sample(n=n_minority_sampled, random_state=42)
            n_minority = len(df_minority)
        
        target_n = n_minority * oversample_factor
        
        if target_n > 0:
            # Oversample minority class with replacement
            df_minority_upsampled = df_minority.sample(n=target_n, replace=True, random_state=42)
            
            # Subsample majority class to match the number of minority samples
            kwargs = {'replace': True} if len(df_majority) < target_n else {'replace': False}
            df_majority_downsampled = df_majority.sample(n=target_n, random_state=42, **kwargs)
            
            # Combine and shuffle
            self.df = pd.concat([df_minority_upsampled, df_majority_downsampled]).reset_index(drop=True)
            self.df = self.df.sample(frac=1, random_state=42).reset_index(drop=True)

        self.set_size = set_size
        self.transform = transform

        self.feature_cols = [c for c in self.df.columns if c not in ["event_id", "cvv", "binary_label"]]

        # Log-transform pT, Energy, and Mass features to compress dynamic range
        for col in self.feature_cols:
            if any(col.endswith(suffix) for suffix in ["_pt", "_e", "_m"]):
                self.df[col] = np.log1p(self.df[col].clip(lower=0))

        features = self.df[self.feature_cols].values
        if len(features) > 0:
            features_tensor = torch.tensor(features, dtype=torch.float32)
            self.feature_means = features_tensor.mean(dim=0)
            self.feature_stds = features_tensor.std(dim=0)
        else:
            self.feature_means = torch.zeros(len(self.feature_cols))
            self.feature_stds = torch.ones(len(self.feature_cols))

        # Group indices by binary label
        self.grouped_indices = self.df.groupby("binary_label").groups
        for k in self.grouped_indices:
            self.grouped_indices[k] = np.array(self.grouped_indices[k])

        self.labels = [0, 1]
        self.label_to_idx = {0: 0, 1: 1}

        total_samples_in_split = len(self.df)
        approx_len = total_samples_in_split // self.set_size
        num_labels = len(self.labels)
        self.dataset_length = (approx_len // num_labels) * num_labels

        if self.dataset_length == 0:
            self.dataset_length = num_labels

    def __len__(self):
        return self.dataset_length

    @property
    def num_classes(self):
        return len(self.labels)

    def __getitem__(self, idx):
        # Use stochastic sampling (no fixed seed) to see different subsets every epoch
        rng = np.random.default_rng()

        label_val = self.labels[idx % len(self.labels)]

        indices = self.grouped_indices.get(label_val, [])
        if len(indices) == 0:
            # Fallback if a class has no samples
            features = torch.zeros(self.set_size, len(self.feature_cols))
            label = torch.tensor(self.label_to_idx[label_val], dtype=torch.long)
            return features, label

        selected_indices = rng.choice(
            indices, self.set_size, replace=(len(indices) < self.set_size)
        )

        features = self.df.iloc[selected_indices][self.feature_cols].values
        features = torch.tensor(features, dtype=torch.float32)

        features = (features - self.feature_means) / (self.feature_stds + 1e-6)

        label_idx = self.label_to_idx[label_val]
        label = torch.tensor(label_idx, dtype=torch.long)

        if self.transform:
            features = self.transform(features)

        return features, label

    def normalization_data(self):
        return self.feature_means, self.feature_stds

    def get_class_weights(self):
        # Since we artificially balanced the data, weights can just be 1.0
        return torch.ones(self.num_classes, dtype=torch.float32)
