import numpy as np
import pandas as pd
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from collections import Counter
from ssl_pipeline import Encoder, VectorQuantizer

# -----------------------------
# CONFIG
# -----------------------------
DATA_DIR = Path("/Fridge/users/bala/sentence_decoding/data/HarvardSentences_Overt/")
FS = 33.33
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


def load_blocks(base_dir):
    blocks = []

    for csv_path, lab_file, block_id in parse_paths(base_dir):
        print(f"Loading {csv_path.name}")
        data = np.loadtxt(csv_path, delimiter=",")
        labels = read_lab_file(lab_file)

        if data.ndim == 1:
            data = data[:, None]

        times = np.arange(len(data)) / FS

        blocks.append({
            "block_id": block_id,
            "data": data,
            "times_sec": times,
            "labels": labels
        })

    return blocks


# -----------------------------
# MODEL HELPERS
# -----------------------------


def load_models(input_dim, model_path, vq_path):
    encoder = Encoder(input_dim).to(DEVICE)
    encoder.load_state_dict(torch.load(model_path, map_location=DEVICE))
    encoder.eval()



    vq = VectorQuantizer(n_embed=64, dim=64).to(DEVICE)
    vq.load_state_dict(torch.load(vq_path, map_location=DEVICE))
    vq.eval()

    return encoder, vq


# -----------------------------
# BLOCK EMBEDDING
# -----------------------------
def create_windows(data, window_size, stride):
    starts = np.arange(0, len(data) - window_size + 1, stride)

    windows = np.stack([
        data[s:s + window_size]
        for s in starts
    ], axis=0)

    return windows, starts


def add_latents_and_codes(
    encoder,
    vq,
    blocks,
    window_sec=2.0,
    stride_sec=0.5
):
    encoder.eval()
    vq.eval()

    window_size = int(window_sec * FS)
    stride = int(stride_sec * FS)

    with torch.no_grad():

        for b in blocks:

            data = b["data"]

            windows, starts = create_windows(
                data,
                window_size,
                stride
            )

            X = torch.tensor(
                windows,
                dtype=torch.float32,
                device=DEVICE
            )

            # (N, T, 64)
            z = encoder.forward_sequence(X)

            N, T, D = z.shape

            z = z.cpu().numpy()

            # ---------------------------------
            # reconstruct continuous timeline
            # ---------------------------------

            total_len = len(data)

            latent_sum = np.zeros((total_len, D))
            latent_count = np.zeros((total_len, 1))

            code_sum = np.zeros((total_len,))
            code_count = np.zeros((total_len,))

            for i, start in enumerate(starts):

                end = start + T

                latent_sum[start:end] += z[i]
                latent_count[start:end] += 1

                z_chunk = torch.tensor(
                    z[i],
                    dtype=torch.float32,
                    device=DEVICE
                )

                _, indices, _ = vq(z_chunk)

                code_sum[start:end] += indices.cpu().numpy()
                code_count[start:end] += 1

            latents = latent_sum / np.maximum(latent_count, 1)

            codes = np.round(
                code_sum / np.maximum(code_count, 1)
            ).astype(int)

            b["latents"] = latents
            b["vq_codes"] = codes

            print(
                f"{b['block_id']} | "
                f"latents={latents.shape} | "
                f"unique_codes={len(np.unique(codes))}"
            )

    return blocks
# -----------------------------
# REGION LOGIC
# -----------------------------
def get_speech_mask(block):
    t = block["times_sec"]
    mask = np.zeros(len(t), dtype=bool)

    for _, row in block["labels"].iterrows():
        mask |= (t >= row["start"]) & (t <= row["stop"])

    return mask


def get_baseline_mask(block):
    t = block["times_sec"]
    labels = block["labels"].reset_index(drop=True)
    mask = np.zeros(len(t), dtype=bool)

    for i in range(len(labels) - 1):
        stop_i = labels.loc[i, "stop"]
        next_start = labels.loc[i + 1, "start"]

        if next_start > stop_i:
            mask |= (t >= stop_i) & (t <= next_start)

    return mask


def get_codes_in_interval(block, start_sec, stop_sec):
    t = block["times_sec"]
    codes = block["vq_codes"]
    mask = (t >= start_sec) & (t <= stop_sec)
    return codes[mask], t[mask]


def extract_speech_codes(block):
    mask = get_speech_mask(block)
    return block["vq_codes"][mask]


def extract_baseline_codes(block):
    mask = get_baseline_mask(block)
    return block["vq_codes"][mask]


def get_top_codes(codes, top_k=10):
    counts = Counter(codes)
    top_codes = [c for c, _ in counts.most_common(top_k)]
    print("Top codes:", top_codes)
    return top_codes


def compare_code_distributions(block, codebook_size=64):
    speech_codes = extract_speech_codes(block)
    baseline_codes = extract_baseline_codes(block)

    speech_counts = np.zeros(codebook_size)
    baseline_counts = np.zeros(codebook_size)

    for c in speech_codes:
        speech_counts[c] += 1
    for c in baseline_codes:
        baseline_counts[c] += 1

    speech_probs = speech_counts / (speech_counts.sum() + 1e-8)
    baseline_probs = baseline_counts / (baseline_counts.sum() + 1e-8)

    return baseline_probs, speech_probs


def compute_code_presence(block, target_codes):
    codes = block["vq_codes"]
    presence = np.isin(codes, target_codes).astype(float)
    block["code_presence"] = presence
    return block


# -----------------------------
# PLOTTING
# -----------------------------
def plot_latent_norm(block):
    t = block["times_sec"]
    Z = block["latents"]
    l2 = np.linalg.norm(Z, axis=1)

    plt.figure(figsize=(12, 4))
    plt.plot(t, l2, label="||z||", lw=1)

    for i, (_, row) in enumerate(block["labels"].iterrows()):
        plt.axvspan(row["start"], row["stop"], color="red", alpha=0.12,
                    label="speech" if i == 0 else None)

    plt.xlabel("Time (s)")
    plt.ylabel("L2 norm")
    plt.title(f"{block['block_id']} - latent norm over time")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_vq_codes(block):
    t = block["times_sec"]
    codes = block["vq_codes"]

    plt.figure(figsize=(12, 3))
    plt.scatter(t, codes, s=5)

    for i, (_, row) in enumerate(block["labels"].iterrows()):
        plt.axvspan(row["start"], row["stop"], color="red", alpha=0.12,
                    label="speech" if i == 0 else None)

    plt.xlabel("Time (s)")
    plt.ylabel("Code")
    plt.title(f"{block['block_id']} - VQ codes over time")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_interval_code_histogram(block, start_sec, stop_sec, codebook_size=64):
    codes, _ = get_codes_in_interval(block, start_sec, stop_sec)

    counts = np.zeros(codebook_size)
    for c in codes:
        counts[c] += 1

    plt.figure(figsize=(10, 4))
    plt.bar(np.arange(codebook_size), counts)
    plt.xlabel("Code")
    plt.ylabel("Count")
    plt.title(f"{block['block_id']} - Code counts in interval {start_sec:.2f} to {stop_sec:.2f}s")
    plt.tight_layout()
    plt.show()


def plot_code_shift(baseline_probs, speech_probs):
    diff = speech_probs - baseline_probs

    plt.figure(figsize=(10, 4))
    plt.bar(np.arange(len(diff)), diff)
    plt.axhline(0, color="black", lw=1)
    plt.xlabel("Code")
    plt.ylabel("Δ probability")
    plt.title("Code usage change (speech - baseline)")
    plt.tight_layout()
    plt.show()


def plot_code_presence(block):
    t = block["times_sec"]
    presence = block["code_presence"]

    plt.figure(figsize=(12, 4))
    plt.plot(t, presence, label="Target code presence", lw=1)

    for i, (_, row) in enumerate(block["labels"].iterrows()):
        plt.axvspan(row["start"], row["stop"], color="red", alpha=0.12,
                    label="speech" if i == 0 else None)

    plt.xlabel("Time (s)")
    plt.ylabel("Presence")
    plt.title(f"{block['block_id']} - Target code presence over time")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_baseline_vs_speech_masks(block):
    t = block["times_sec"]
    baseline = get_baseline_mask(block).astype(float)
    speech = get_speech_mask(block).astype(float)

    plt.figure(figsize=(12, 3))
    plt.plot(t, baseline, label="baseline", lw=1)
    plt.plot(t, speech, label="speech", lw=1)
    plt.xlabel("Time (s)")
    plt.ylabel("Mask")
    plt.title(f"{block['block_id']} - Baseline vs speech regions")
    plt.legend()
    plt.tight_layout()
    plt.show()


# -----------------------------
# MAIN
# -----------------------------
if __name__ == "__main__":
    blocks = load_blocks(DATA_DIR)

    input_dim = blocks[0]["data"].shape[1]
    SRC_DIR = Path(__file__).resolve().parent
    MODEL_PATH = SRC_DIR.parent / "models" / "encoder.pth"
    VQ_PATH = SRC_DIR.parent / "models" / "vq.pth"

    encoder, vq = load_models(input_dim, MODEL_PATH, VQ_PATH)
    blocks = add_latents_and_codes(encoder, vq, blocks)

    b = blocks[3]

    plot_baseline_vs_speech_masks(b)
    plot_vq_codes(b)
    plot_latent_norm(b)

    baseline_codes = extract_baseline_codes(b)
    speech_codes = extract_speech_codes(b)

    print(f"Baseline samples: {len(baseline_codes)}")
    print(f"Speech samples: {len(speech_codes)}")
    print(f"Unique baseline codes: {len(np.unique(baseline_codes))}")
    print(f"Unique speech codes: {len(np.unique(speech_codes))}")

    top_baseline_codes = get_top_codes(baseline_codes, top_k=10)

    baseline_probs, speech_probs = compare_code_distributions(b)
    plot_code_shift(baseline_probs, speech_probs)

    b = compute_code_presence(b, top_baseline_codes)
    plot_code_presence(b)

    # example interval query
    start_sec, stop_sec = 25.00, 25.60
    codes_interval, times_interval = get_codes_in_interval(b, start_sec, stop_sec)
    print(f"Codes in interval {start_sec:.2f}-{stop_sec:.2f}:")
    print(codes_interval)

    plot_interval_code_histogram(b, start_sec, stop_sec)