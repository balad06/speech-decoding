import numpy as np
import pandas as pd
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import pickle
import re


# -----------------------------
# Utilities
# -----------------------------
def sequence_contrastive_loss(s1, s2, temperature=0.1, max_positions=None):
    """
    s1, s2: (B, T, D)
    Flattens time and applies NT-Xent across aligned timesteps.
    max_positions: optional cap to reduce memory usage
    """
    B, T, D = s1.shape

    if max_positions is not None and T > max_positions:
        idx = torch.linspace(0, T - 1, steps=max_positions, device=s1.device).long()
        s1 = s1[:, idx, :]
        s2 = s2[:, idx, :]
        T = max_positions

    s1 = s1.reshape(B * T, D)
    s2 = s2.reshape(B * T, D)

    return contrastive_loss(s1, s2, temperature=temperature)
def contrastive_loss(z1, z2, temperature=0.1):
    batch_size = z1.size(0)
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)

    z = torch.cat([z1, z2], dim=0)                     
    sim = torch.matmul(z, z.T) / temperature          

    mask = torch.eye(2 * batch_size, device=z.device, dtype=torch.bool)
    sim = sim.masked_fill(mask, -1e9)

    labels = torch.arange(batch_size, device=z.device)
    labels = torch.cat([labels + batch_size, labels])

    return F.cross_entropy(sim, labels)


def augment(x, noise_std=0.01, drop_prob=0.05):
    x = x + noise_std * torch.randn_like(x)
    mask = (torch.rand_like(x) > drop_prob).float()
    return x * mask


def create_windows(data, window_size, stride):
    starts = np.arange(0, len(data) - window_size + 1, stride)
    windows = np.stack([data[s:s + window_size] for s in starts], axis=0)
    return windows, starts


def read_lab_file(lab_file):
    return pd.read_csv(lab_file, sep="\t", names=["start", "stop", "sentence"])


def parse_paths(base_dir):
    """
    """
    preproc_dir = base_dir / "preprocessed"
    csvs = sorted(preproc_dir.glob("*.csv"))
    out = []

    for csv_path in csvs:
        name = csv_path.name
        if f"_Overt_" not in name:
            continue

        date_part = name.split(f"_Overt_")[0]
        block_part = name.split(f"_Overt_")[1].replace(".csv", "")
        lab_file = base_dir / date_part / f"HarvardSentences_Overt_{block_part}_trials.lab"

        if lab_file.exists():
            out.append((csv_path, lab_file, f"{date_part}_{block_part}"))
        else:
            print(f"Missing label file for {csv_path.name}: {lab_file}")

    return out


# -----------------------------
# Model
# -----------------------------
class VectorQuantizer(nn.Module):
    def __init__(self, n_embed, dim, beta=0.25):
        super().__init__()
        self.embedding = nn.Parameter(torch.randn(n_embed, dim))
        self.beta = beta

    def forward(self, z):
        original_shape = z.shape

        # flatten if sequence input
        if z.dim() == 3:
            B, T, D = z.shape
            z = z.reshape(B * T, D)

        # normalize
        z = F.normalize(z, dim=1)
        embed = F.normalize(self.embedding, dim=1)

        # distances
        dist = (
            z.pow(2).sum(1, keepdim=True)
            - 2 * z @ embed.t()
            + embed.pow(2).sum(1)
        )

        indices = torch.argmin(dist, dim=1)

        z_q = embed[indices]

        loss = self.beta * F.mse_loss(z.detach(), z_q)

        # restore shape
        if len(original_shape) == 3:
            z_q = z_q.reshape(B, T, D)
            indices = indices.reshape(B, T)

        return z_q, indices, loss




class Encoder(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, latent_dim=64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(input_dim, hidden_dim, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2),
            nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(hidden_dim, latent_dim)
        self.seq_fc = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        h = self.conv(x)
        h = self.pool(h).squeeze(-1)
        return self.fc(h)

    def forward_sequence(self, x):
        x = x.permute(0, 2, 1)
        h = self.conv(x)                 # (B, hidden, T)
        h = h.permute(0, 2, 1)           # (B, T, hidden)
        z = self.seq_fc(h)               # (B,T,latent)
        return z


class WindowDataset(Dataset):
    def __init__(self, X):
        self.X = torch.tensor(X, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx]
        return x, augment(x), augment(x)


# -----------------------------
# Data loading
# -----------------------------
def parse_paths_mimed(base_dir):
    preproc_dir = base_dir / "preprocessed"
    csvs = sorted(preproc_dir.rglob("*.csv"))

    out = []

    for csv_file in csvs:

        try:
            date = csv_file.stem[0:10]

            block = int(
                re.search(r'Block(\d+)', csv_file.stem).group(1)
            )

            if block < 10:
                block_str = "00" + str(block)
            else:
                block_str = "0" + str(block)

            lab_file = (
                base_dir
                / date
                / f"Metzger2023Sentences_Mimed_Block{block_str}.lab"
            )

            if lab_file.exists():
                out.append(
                    (
                        csv_file,
                        lab_file,
                        f"{date}_Block{block_str}"
                    )
                )
            else:
                print(f"Missing label file: {lab_file}")

        except Exception as e:
            print(f"Failed parsing {csv_file}")
            print(e)

    return out
def load_blocks_mimed(base_dir, fs, window_size, stride):
    blocks = []

    for csv_path, lab_file, block_id in parse_paths_mimed(base_dir):
        print(f"Loading {csv_path.name}")
        data = np.loadtxt(csv_path, delimiter=",")
        labels = read_lab_file(lab_file)

        X_block, starts = create_windows(data, window_size, stride)
        print(X_block.shape)
        # window center times in seconds, within block
        centers = (starts + window_size / 2) / fs
        
        block = {
            "block_id": block_id,
            "data": data,
            "labels": labels,
            "windows": X_block,
            "window_starts": starts,
            "window_centers_sec": centers,
        }
        blocks.append(block)

    return blocks
def load_blocks(base_dir, fs, window_size, stride):
    blocks = []

    for csv_path, lab_file, block_id in parse_paths(base_dir):
        print(f"Loading {csv_path.name}")
        data = np.loadtxt(csv_path, delimiter=",")
        labels = read_lab_file(lab_file)

        X_block, starts = create_windows(data, window_size, stride)
        print(X_block.shape)
        # window center times in seconds, within block
        centers = (starts + window_size / 2) / fs
        
        block = {
            "block_id": block_id,
            "data": data,
            "labels": labels,
            "windows": X_block,
            "window_starts": starts,
            "window_centers_sec": centers,
        }
        blocks.append(block)

    return blocks


def concatenate_windows(blocks):
    X = np.concatenate([b["windows"] for b in blocks], axis=0)
    groups = []
    for i, b in enumerate(blocks):
        groups.extend([i] * len(b["windows"]))
    return X, np.array(groups)


# -----------------------------
# Training
# -----------------------------

def train_encoder(
    X,
    input_dim,
    latent_dim=64,
    hidden_dim=128,
    batch_size=128,
    epochs=50,
    lr=1e-3,
    device="cuda",
):
    model = Encoder(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        latent_dim=latent_dim
    ).to(device)

    vq = VectorQuantizer(n_embed=64, dim=latent_dim).to(device)

    ds = WindowDataset(X)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True)

    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(vq.parameters()),
        lr=lr
    )
    train_losses = []
    model.train()

    for epoch in range(epochs):
        losses = []
        cl_losses = []
        vq_losses = []
        code_usage = []

        for _, x1, x2 in dl:
            x1 = x1.to(device)
            x2 = x2.to(device)

            # =====================
            # SimCLR (MAIN OBJECTIVE)
            # =====================
            z1 = model.forward_sequence(x1)
            z2 = model.forward_sequence(x2)

            cl_loss = sequence_contrastive_loss(z1, z2,max_positions=16)

            # =====================
            # VQ (AUXILIARY)
            # =====================
            z = torch.cat([z1, z2], dim=0)

            z_q, indices, vq_loss = vq(z)

            # =====================
            # TOTAL LOSS
            # =====================
            loss = cl_loss + 0.05 * vq_loss   # small weight!

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            losses.append(loss.item())
            cl_losses.append(cl_loss.item())
            vq_losses.append(vq_loss.item())
            code_usage.append(len(torch.unique(indices)))
        meanloss=np.mean(losses)
        train_losses.append(meanloss)

        print(
            f"Epoch {epoch+1:03d} | "
            f"total={np.mean(losses):.4f} "
            f"cl={np.mean(cl_losses):.4f} "
            f"vq={np.mean(vq_losses):.4f} "
            f"codes={np.mean(code_usage):.1f}"
        )

    model.eval()
    plt.figure(figsize=(6, 4))
    plt.plot(train_losses, label="Train loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training loss curve")
    plt.legend()
    plt.grid()
    plt.show()
  
    return model, vq


def embed_blocks(model, blocks, device="cuda"):
    model.eval()
    with torch.no_grad():
        for b in blocks:
            X = torch.tensor(b["windows"], dtype=torch.float32, device=device)
            print(X.shape)
            Z = model(X).cpu().numpy()
            print(Z.shape)
            z_f=model.forward_sequence(X)
            print(z_f.shape)
            b["latents"] = Z
    return blocks
def add_vq_codes(model, vq, blocks, device="cuda"):
    model.eval()
    with torch.no_grad():
        for b in blocks:
            X = torch.tensor(b["windows"], dtype=torch.float32, device=device)

            z = model(X)
            z_q, indices, _ = vq(z)

            b["latents"] = z.cpu().numpy()
            b["vq_codes"] = indices.cpu().numpy()

            print(f"{b['block_id']}: unique codes = {len(np.unique(b['vq_codes']))}")

    return blocks

# -----------------------------
# Event-locked epoching
# -----------------------------








# -----------------------------
# Plotting
# -----------------------------



# -----------------------------
# Main pipeline
# -----------------------------
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    data = Path("/Fridge/users/bala/sentence_decoding/data/HarvardSentences_Overt/")
    mimed_data = Path("/Fridge/users/bala/sentence_decoding/data/Metzger2023Sentences/")  

    fs = 33.33
    window_sec = 2        
    stride_sec = 0.5        
    window_size = round(window_sec * fs)
    stride = round(stride_sec * fs)

    print(f"window_size={window_size}, stride={stride}, fs={fs:.3f}")

    # ----- Load blocks
    overt_blocks = load_blocks(data, fs, window_size, stride)
    # mimed_blocks = load_blocks_mimed(mimed_data, fs, window_size, stride)
    X_overt, overt_groups = concatenate_windows(overt_blocks)
    # X_mimed, mimed_groups = concatenate_windows(mimed_blocks)
    # n_mimed = int(0.2 * len(X_overt))

    # idx = np.random.choice(
        # len(X_mimed),
        # n_mimed,
        # replace=False
    # )

    # X_mimed_subset = X_mimed[idx]
    print("Overt windows:", X_overt.shape)
    # X_ssl = np.concatenate(
    # [X_overt, X_mimed_subset],
    # axis=0
# )

    print("SSL training windows:", X_overt.shape)
    encoder, vq = train_encoder(
    X_overt,
    input_dim=X_overt.shape[2],
    latent_dim=64,
    hidden_dim=128,
    batch_size=128,
    epochs=50,
    lr=1e-3,
    device=device    )
    SRC_DIR = Path(__file__).resolve().parent
    MODEL_PATH = SRC_DIR.parent / "models"
    save_dir = Path("models")  # or your preferred directory
    save_dir.mkdir(exist_ok=True)

    # Save encoder and VQ state_dicts (recommended: smaller, portable)
    torch.save(encoder.state_dict(), save_dir / "encoder.pth")
    torch.save(vq.state_dict(), save_dir / "vq.pth")

    # # Optionally save PCA too
    # with open(save_dir / "pca.pkl", "wb") as f:
    #     pickle.dump(pca, f)

    # Also save blocks for quick plotting (if needed)
    with open(save_dir / "overt_blocks.pkl", "wb") as f:
        pickle.dump(overt_blocks, f)

    print("Models saved!")
    # overt_blocks = embed_blocks(encoder, overt_blocks, device=device)
    # overt_blocks=add_vq_codes(encoder,vq,overt_blocks,device =device)

  



