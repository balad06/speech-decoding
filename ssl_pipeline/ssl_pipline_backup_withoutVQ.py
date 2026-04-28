import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
import mne
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd
from sklearn.preprocessing import LabelEncoder


def contrastive_loss(z1, z2, temperature=0.1):
    """
    Full SimCLR-style contrastive loss
    z1, z2: (batch_size, latent_dim)
    """

    batch_size = z1.size(0)

    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)

    z = torch.cat([z1, z2], dim=0)

    sim = torch.matmul(z, z.T) / temperature

    mask = torch.eye(2 * batch_size, device=z.device).bool()
    sim = sim.masked_fill(mask, -1e9)

    labels = torch.arange(batch_size, device=z.device)
    labels = torch.cat([labels + batch_size, labels])

    loss = F.cross_entropy(sim, labels)

    return loss


class Encoder(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, latent_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(input_dim, hidden_dim, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        self.fc = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x):
        # x: (batch, T, C)
        x = x.permute(0, 2, 1)  # (batch, C, T)
        x = self.net(x).squeeze(-1)
        return self.fc(x)


def augment(x):
    noise = x + 0.01 * torch.randn_like(x)
    mask = (torch.rand_like(x) > 0.1).float()
    return noise * mask


def create_windows(data, window_size=100, stride=50):
    windows = []
    for i in range(0, len(data) - window_size, stride):
        windows.append(data[i:i + window_size])
    return np.array(windows)


def assign_labels_to_windows(labels_df, num_windows, window_size, stride, fs):
    window_labels = []
    for i in range(num_windows):
        start_time = (i * stride) / fs
        end_time = (i * stride + window_size) / fs
        match = labels_df[
            (labels_df["start"] <= end_time) &
            (labels_df["stop"] >= start_time)
        ]
        if len(match) > 0:
            window_labels.append(match.iloc[0]["sentence"])
        else:
            window_labels.append("silence")
    return window_labels


if __name__ == "__main__":
    data_dir = Path("/Fridge/users/bala/sentence_decoding/data/HarvardSentences_Overt/")
    preproc_dir = data_dir / "preprocessed"

#--parameters
    fs = 1000 / 6        # Hz
    window_sec = 2.0     # e.g. 2 seconds
    stride_sec = 1.0     # e.g. 1 second step
    window_size = int(window_sec * fs)
    stride = int(stride_sec * fs)
    print(f"Using window_size={window_size} samples, stride={stride} samples")

    all_windows = []
    all_window_labels = []

 
    for csv_path in sorted(preproc_dir.glob("*.csv")):
        print(f"Loading {csv_path}")
        data = np.loadtxt(csv_path, delimiter=",")  # (T, C)
        name = csv_path.name  
        date_part = name.split("_Overt_")[0]       
        block_part = name.split("_Overt_")[1].replace(".csv", "") 
        lab_file = data_dir / date_part / f"HarvardSentences_Overt_{block_part}_trials.lab"

        labels = pd.read_csv(
            lab_file,
            sep="\t",
            names=["start", "stop", "sentence"]
        )

        X_block = create_windows(data, window_size=window_size, stride=stride)
        print(f"{csv_path.name}: X_block.shape = {X_block.shape}")

        window_labels_block = assign_labels_to_windows(
            labels,
            num_windows=X_block.shape[0],
            window_size=window_size,
            stride=stride,
            fs=fs
        )

        all_windows.append(X_block)
        all_window_labels.extend(window_labels_block)

    # concatenate all blocks
    X = np.concatenate(all_windows, axis=0)
    print("Total windows:", X.shape[0], "Window shape:", X.shape[1:])

    encoder = Encoder(input_dim=X.shape[2]).cuda()
    optimizer = torch.optim.Adam(encoder.parameters(), lr=1e-3)

    X_tensor = torch.tensor(X, dtype=torch.float32).cuda()
    print(X_tensor.shape)
    # simple contrastive training
    batch_size = 64
    epochs = 50
    for epoch in range(epochs):
        idx = torch.randperm(len(X_tensor))[:batch_size]
        batch = X_tensor[idx]

        x1 = augment(batch)
        x2 = augment(batch)

        z1 = encoder(x1)
        z2 = encoder(x2)

        loss = contrastive_loss(z1, z2)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        print(f"Epoch {epoch}, Loss: {loss.item():.4f}")

    # embed all windows
    with torch.no_grad():
        Z = encoder(X_tensor).cpu().numpy()

    # optional: PCA to 2D if latent_dim > 2
    # if Z.shape[1] > 2:
    #     pca = PCA(n_components=2)
    #     Z_plot = pca.fit_transform(Z)
    # else:
    #     Z_plot = Z
    window_times = (np.arange(len(Z)) * stride) / fs
    print(window_times.shape)
    le = LabelEncoder()
    y = le.fit_transform(all_window_labels)


    start_idx = 99  
    end_idx = 198     

    # Z_trial = Z[start_idx:end_idx]

    pca = PCA()
    Z_pca = pca.fit_transform(Z) 

    explained_var = pca.explained_variance_ratio_

    plt.figure(figsize=(10, 5))
    plt.bar(range(0, 15), explained_var[0:15])

    plt.xlabel("Principal Component")
    plt.ylabel("Explained Variance Ratio")
    plt.title("Variance Explained by Each Principal Component")

    plt.tight_layout()
    plt.show()
    # pca = PCA(n_components=2)
    # Z_pca = pca.fit_transform(Z)

    plt.figure(figsize=(12, 5))

    plt.plot(window_times, Z_pca[:, 0], label="PC1")
    plt.plot(window_times, Z_pca[:, 1], label="PC2")
    label_changes = np.where(np.array(all_window_labels[:-1]) != np.array(all_window_labels[1:]))[0]
    # Add sentence boundaries
    for idx in label_changes:
        plt.axvline(window_times[idx], linestyle="--", alpha=0.2)

    plt.xlabel("Time (s)")
    plt.ylabel("Latent activity")
    plt.title("Latent dynamics over time")
    plt.legend()
    plt.show()

    plt.figure(figsize=(12, 6))

    # plt.imshow(Z.T, aspect="auto", extent=[window_times[0], window_times[-1], 0, Z.shape[1]])

    # for _, row in labels.iterrows():
    #     plt.axvline(row["start"], color="white", linestyle="--", alpha=0.3)

    # plt.xlabel("Time (s)")
    # plt.ylabel("Latent dimension")
    # plt.title("Latent representation over time")
    # plt.colorbar()
    # plt.show()


