import numpy as np
import pandas as pd
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from collections import Counter
from ssl_pipeline import Encoder,VectorQuantizer
# -----------------------------
# CONFIG
# -----------------------------
DATA_DIR = Path("/Fridge/users/bala/sentence_decoding/data/HarvardSentences_Overt/")
FS = 33.33
WINDOW_SEC = 2.0

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------------
# DATA LOADING
# -----------------------------
def read_lab_file(lab_file):
    return pd.read_csv(lab_file, sep="\t", names=["start", "stop", "sentence"])


def parse_paths(base_dir):
    preproc_dir = base_dir / "preprocessed"
    csvs = sorted(preproc_dir.glob("*.csv"))
    out = []

    for csv_path in csvs:
        if "_Overt_" not in csv_path.name:
            continue

        date_part = csv_path.name.split("_Overt_")[0]
        block_part = csv_path.name.split("_Overt_")[1].replace(".csv", "")

        lab_file = base_dir / date_part / f"HarvardSentences_Overt_{block_part}_trials.lab"

        if lab_file.exists():
            out.append((csv_path, lab_file, f"{date_part}_{block_part}"))

    return out


def create_windows(data, window_size, stride_sec=0.5):
    stride = int(stride_sec * FS)
    starts = np.arange(0, len(data) - window_size + 1, stride)
    windows = np.stack([data[s:s + window_size] for s in starts])
    centers = (starts + window_size / 2) / FS
    return windows, centers


def load_blocks(base_dir):
    window_size = int(WINDOW_SEC * FS)
    blocks = []

    for csv_path, lab_file, block_id in parse_paths(base_dir):
        print(f"Loading {csv_path.name}")

        data = np.loadtxt(csv_path, delimiter=",")
        labels = read_lab_file(lab_file)

        windows, centers = create_windows(data, window_size)

        blocks.append({
            "block_id": block_id,
            "data": data,
            "labels": labels,
            "windows": windows,
            "window_centers_sec": centers
        })

    return blocks


# -----------------------------
# MODEL
# -----------------------------



# -----------------------------
# EMBEDDING
# -----------------------------
def embed_blocks(encoder, blocks):
    encoder.eval()
    
    with torch.no_grad():
        for b in blocks:
            X = torch.tensor(b["windows"], dtype=torch.float32, device=DEVICE)
            z = encoder(X).cpu().numpy()
            b["latents"] = z
    return blocks


def add_vq_codes(encoder, vq, blocks):
    encoder.eval()
    with torch.no_grad():
        for b in blocks:
            X = torch.tensor(b["windows"], dtype=torch.float32, device=DEVICE)
            z = encoder(X)
            _, indices, _ = vq(z)

            b["vq_codes"] = indices.cpu().numpy()
    return blocks


# -----------------------------
# EVENT-LOCKED ANALYSIS
# -----------------------------




# -----------------------------
# PLOTTING
# -----------------------------
def plot_l2_norm(block):
    Z = block["latents"]  # (num_windows, dim)
    t = block["window_centers_sec"]

    l2 = np.linalg.norm(Z, axis=1)

    plt.figure(figsize=(12, 4))
    plt.plot(t, l2, label="L2 norm")

    for i, (_, row) in enumerate(block["labels"].iterrows()):
        plt.axvline(
            row["start"], color="r", alpha=0.3,
            label="start" if i == 0 else None
        )
        plt.axvline(
            row["stop"], color="g", alpha=0.3,
            label="stop" if i == 0 else None
        )

    plt.xlabel("Time (s)")
    plt.ylabel("||z||")
    plt.title(f"{block['block_id']} - Latent L2 norm over time")
    plt.legend()
    plt.tight_layout()
    plt.show()
def plot_pcs(block):
    t = block["window_centers_sec"]
    Z = block["latents"]

    plt.figure(figsize=(10, 4))
    plt.plot(t, Z[:, 0], label="PC1")
    # plt.plot(t, Z[:, 1], label="PC2")

    for s in block["labels"]["start"]:
        plt.axvline(s, color="r", alpha=0.2)

    plt.title("PCs over time")
    plt.legend()
    plt.show()


def plot_vq(block):
    t = block["window_centers_sec"]
    codes = block["vq_codes"]

    plt.figure(figsize=(10, 3))
    plt.scatter(t, codes, s=8)

    for s in block["labels"]["start"]:
        plt.axvline(s, color="r", alpha=0.2)

    plt.title("VQ codes over time")
    plt.show()



def plot_variance_explained(Z, n_components=15, title="Variance explained"):
    pca = PCA()
    Z_pca = pca.fit_transform(Z)
    evr = pca.explained_variance_ratio_

    plt.figure(figsize=(8, 4))
    plt.bar(np.arange(1, n_components + 1), evr[:n_components])
    plt.xlabel("Principal component")
    plt.ylabel("Explained variance ratio")
    plt.title(title)
    plt.tight_layout()
    plt.show()

    return pca, Z_pca, evr

def plot_vq_codes(block):
    t = block["window_centers_sec"]
    codes = block["vq_codes"]

    plt.figure(figsize=(12, 3))
    plt.scatter(t, codes, s=5)

    for i, (_, row) in enumerate(block["labels"].iterrows()):
        plt.axvline(row["start"], color="red", alpha=0.3,
                    label="start" if i == 0 else None)

    plt.xlabel("Time (s)")
    plt.ylabel("Code")
    plt.title(f"{block['block_id']} - VQ codes over time")
    plt.legend()
    plt.show()

def extract_speech_codes(block):
    t = block["window_centers_sec"]
    codes = block["vq_codes"]
    labels = block["labels"]

    speech_codes = []

    for _, row in labels.iterrows():
        mask = (t >= row["start"]) & (t <= row["stop"])
        speech_codes.extend(codes[mask])

    return np.array(speech_codes)
def compare_code_distributions(block, codebook_size=64):
    speech_codes = extract_speech_codes(block)
    baseline_codes = extract_baseline_codes(block)

    pre_counts = np.zeros(codebook_size)
    speech_counts = np.zeros(codebook_size)

    for c in baseline_codes:
        pre_counts[c] += 1
    for c in speech_codes:
        speech_counts[c] += 1

    pre_probs = pre_counts / (pre_counts.sum() + 1e-8)
    speech_probs = speech_counts / (speech_counts.sum() + 1e-8)

    return pre_probs, speech_probs

def plot_code_shift(pre_probs, speech_probs):
    diff = speech_probs - pre_probs

    plt.figure(figsize=(10, 4))
    plt.bar(np.arange(len(diff)), diff)
    plt.axhline(0, color="black")

    plt.title("Code usage change (speech - baseline)")
    plt.xlabel("Code")
    plt.ylabel("Δ probability")
    plt.show()

def extract_baseline_codes(block):
    t = block["window_centers_sec"]
    codes = block["vq_codes"]
    labels = block["labels"].reset_index(drop=True)

    baseline_codes = []

    for i in range(len(labels) - 1):
        stop = labels.loc[i, "stop"]
        next_start = labels.loc[i + 1, "start"]

        mask = (t >= stop) & (t <= next_start)
        baseline_codes.extend(codes[mask])

    baseline_codes = np.array(baseline_codes)
    print(f"Collected {len(baseline_codes)} baseline codes")
    print(f"Unique baseline codes: {len(np.unique(baseline_codes))}")
    return baseline_codes
def get_top_codes(baseline_codes, top_k=10):
    counts = Counter(baseline_codes)
    top_codes = [c for c, _ in counts.most_common(top_k)]

    print("Top baseline codes:", top_codes)
    return top_codes



def compute_code_presence(block, target_codes):
    codes = block["vq_codes"]

    # 1 if code is in baseline set, 0 otherwise
    presence = np.isin(codes, target_codes).astype(float)

    block["code_presence"] = presence
    return block
def plot_code_presence(block):
    t = block["window_centers_sec"]
    presence = block["code_presence"]

    plt.figure(figsize=(12, 4))
    plt.plot(t, presence, label="Baseline code presence")

    for i, (_, row) in enumerate(block["labels"].iterrows()):
        plt.axvline(row["start"], color="r", alpha=0.3,
                    label="start" if i == 0 else None)

    plt.xlabel("Time (s)")
    plt.ylabel("Presence (0/1)")
    plt.title(f"{block['block_id']} - Baseline code presence")
    plt.legend()
    plt.show()



# -----------------------------
# MAIN
# -----------------------------
if __name__ == "__main__":
    blocks = load_blocks(DATA_DIR)

    input_dim = blocks[0]["windows"].shape[2]
    SRC_DIR = Path(__file__).resolve().parent
    MODEL_PATH = SRC_DIR.parent / "models" /"encoder.pth"
    VQ_PATH=SRC_DIR.parent / "models" / "vq.pth"
    encoder = Encoder(input_dim).to(DEVICE)
    encoder.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))

    vq = VectorQuantizer(n_embed=64, dim=64).to(DEVICE)
    vq.load_state_dict(torch.load(VQ_PATH, map_location=DEVICE))

    blocks = embed_blocks(encoder, blocks)
    blocks = add_vq_codes(encoder, vq, blocks)

    # PCA
    Z_all = np.concatenate([b["latents"] for b in blocks])
    pca = PCA(n_components=8).fit(Z_all)

    b=blocks[0]
    print(b["windows"].shape)
    print(b['latents'].shape)
    # plot_l2_norm(b)
    for b in blocks:
        b["latents"] = pca.transform(b["latents"])

    # pick block
    b = blocks[3]
    # b = overt_blocks[0]  # pick a block

    baseline_codes = extract_baseline_codes(b)

    top_codes = get_top_codes(baseline_codes, top_k=5)
    # b = compute_code_density(b, top_codes, window_sec=2.0)

    # plot_code_density(b)
    pre_probs, speech_probs= compare_code_distributions(b)
    b= compute_code_presence(b,top_codes)
    plot_code_presence(b)
    # rel_time, mean, std = compute_density_trial_average(b)
    # plot_density_average(rel_time, mean, std)

# Step 6 + 7 (IMPORTANT)
    # rel_time, mean_signal, std_signal = compute_trial_average(b)
    # plot_trial_average(rel_time, mean_signal, std_signal)
    # Example: run on overt_blocks
#     summary_df = run_code_drop_analysis(
#     blocks,
#     codebook_size=64,
#     ref_start=0.0,
#     ref_len=0.5,
#     smooth_win=7,
#     onset_search_after=0.0
#     )

# summary_df

    # summaries
    plot_pcs(b)
    # plot_vq(b)
    # plot_event_pc(b)
    # plot_event_vq(b)
    plot_l2_norm(b)
    pre_probs, speech_probs= compare_code_distributions(b)
    plot_code_shift(pre_probs,speech_probs)
#     # reuslts=compare_code_distributions(b)
#     # print(reuslts)
#     Z_overt = np.concatenate([b["latents"] for b in blocks], axis=0)
#     pca = PCA(n_components=8)
#     pca.fit(Z_overt)

#     for b in blocks:
#         b["latents_pca"] = pca.transform(b["latents"])

#     for b in blocks:
#         b["latents"] = b["latents_pca"]

#     plot_variance_explained(Z_overt, n_components=15, title="Overt latent variance explained")
#     b = blocks[0]
#     plot_vq_codes(b)
#     window_times = b["window_centers_sec"]
#     print(len(window_times))
#     Z_pca = b["latents"]  
#     print(b['latents'].shape)
    

#     block_len_sec = len(b["data"]) / 33.33
#     print("Block length (s):", block_len_sec)

#     print("First/last window center (s):",
#       b["window_centers_sec"][0],
#       b["window_centers_sec"][-1])

#     plt.figure(figsize=(12, 4))
#     # plt.xlim(0, 100) 
#     plt.plot(window_times, Z_pca[:, 0], label="PC1")
#     plt.plot(window_times, Z_pca[:, 1], label="PC2")
# # Mark sentence boundaries
#     for _, row in b["labels"].iterrows():
#         plt.axvline(row["start"], color="r", alpha=0.3, linestyle="--", label="start" if _ == 0 else "")
#         plt.axvline(row["stop"], color="g", alpha=0.3, linestyle="--", label="stop" if _ == 0 else "")
#     plt.xlabel("Time (s)")
#     plt.ylabel("PC score")
#     plt.title(f"Block {b['block_id']}: PC1/PC2 vs cue boundaries")
#     plt.legend()
#     plt.show()
#     labels=b["labels"]
#     pc1 = b["latents_pca"][:, 0]
#     t   = b["window_centers_sec"]

#     half_width = 0.5

#     plt.figure(figsize=(12, 5))
#     plt.plot(t, pc1, color='steelblue', linewidth=1, label='PC1')

#     for i, (_, row) in enumerate(labels.iterrows()):
#         start = row["start"]
#         # narrow band around start
#         plt.axvspan(start - half_width, start + half_width,
#                     color='orange', alpha=0.15 if i>0 else 0.25,
#                     label='start ±0.5s' if i == 0 else None)

#     plt.xlabel("Time (s)")
#     plt.ylabel("PC1 score")
#     plt.title(f"{b['block_id']}: PC1 with regions around starts highlighted")
#     plt.legend()
#     plt.grid(alpha=0.3)
#     plt.tight_layout()
#     plt.show()