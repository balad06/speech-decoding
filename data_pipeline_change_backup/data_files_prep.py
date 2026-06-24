

import numpy as np
import pandas as pd
from pathlib import Path
import pickle
import random
import re




FS = 33.33

WINDOW_SEC = 2.0
STRIDE_SEC = 0.5

WINDOW_SIZE = round(WINDOW_SEC * FS)
STRIDE = round(STRIDE_SEC * FS)

RANDOM_SEED = 42

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


# =========================================================
# PATHS
# =========================================================

OVERT_DIR = Path(
    "/Fridge/users/bala/sentence_decoding/data/HarvardSentences_Overt/"
)

MIMED_DIR = Path(
    "/Fridge/users/bala/sentence_decoding/data/Metzger2023Sentences/"
)

SAVE_DIR = Path("/Fridge/users/bala/sentence_decoding/datab/prepared_ssl_decoder_data")
SAVE_DIR.mkdir(exist_ok=True, parents=True)



def read_lab_file(lab_file):
    return pd.read_csv(
        lab_file,
        sep="\t",
        names=["start", "stop", "sentence"]
    )


def create_windows(data, window_size, stride):
    starts = np.arange(
        0,
        len(data) - window_size + 1,
        stride
    )

    windows = np.stack(
        [data[s:s + window_size] for s in starts],
        axis=0
    )

    return windows, starts


# =========================================================
# PARSE OVERT
# =========================================================

def parse_paths_overt(base_dir):

    preproc_dir = base_dir / "preprocessed"

    csvs = sorted(preproc_dir.glob("*.csv"))

    out = []

    for csv_path in csvs:

        name = csv_path.name

        if "_Overt_" not in name:
            continue

        date_part = name.split("_Overt_")[0]

        block_part = (
            name.split("_Overt_")[1]
            .replace(".csv", "")
        )

        lab_file = (
            base_dir
            / date_part
            / f"HarvardSentences_Overt_{block_part}_trials.lab"
        )

        if lab_file.exists():

            out.append(
                (
                    csv_path,
                    lab_file,
                    f"{date_part}_{block_part}",
                    "overt"
                )
            )

    return out


# =========================================================
# PARSE MIMED
# =========================================================

def parse_paths_mimed(base_dir):

    preproc_dir = base_dir / "preprocessed"

    csvs = sorted(preproc_dir.rglob("*.csv"))

    out = []

    for csv_file in csvs:

        try:

            date = csv_file.stem[0:10]

            block = int(
                re.search(
                    r'Block(\d+)',
                    csv_file.stem
                ).group(1)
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
                        f"{date}_Block{block_str}",
                        "mimed"
                    )
                )

        except Exception as e:

            print(f"Failed parsing {csv_file}")
            print(e)

    return out


# =========================================================
# LOAD SENTENCE SAMPLES
# =========================================================

def load_sentence_samples(path_list):

    samples = []

    for csv_path, lab_file, block_id, dataset_type in path_list:

        print(f"Loading {csv_path.name}")

        data = np.loadtxt(csv_path, delimiter=",")

        if data.ndim == 1:
            data = data[:, None]

        labels = read_lab_file(lab_file)

        for sentence_idx, row in labels.iterrows():

            start_sec = row["start"]
            stop_sec = row["stop"]
            sentence = row["sentence"]

            start_idx = int(start_sec * FS)
            stop_idx = int(stop_sec * FS)

            segment = data[start_idx:stop_idx]

            if len(segment) < WINDOW_SIZE:
                continue

            sample = {

                "neural": segment.astype(np.float32),

                "sentence": sentence,

                "dataset": dataset_type,

                "block_id": block_id,

                "start_sec": float(start_sec),

                "stop_sec": float(stop_sec),
            }

            samples.append(sample)

    return samples


# =========================================================
# SPLIT
# =========================================================

def split_samples(samples):

    random.shuffle(samples)

    n = len(samples)

    n_train = int(TRAIN_RATIO * n)
    n_val = int(VAL_RATIO * n)

    train_samples = samples[:n_train]

    val_samples = samples[
        n_train:n_train + n_val
    ]

    test_samples = samples[
        n_train + n_val:
    ]

    return train_samples, val_samples, test_samples


# =========================================================
# SSL WINDOW CREATION
# =========================================================

def samples_to_ssl_windows(samples):

    X = []

    metadata = []

    for sample_idx, sample in enumerate(samples):

        windows, starts = create_windows(
            sample["neural"],
            WINDOW_SIZE,
            STRIDE
        )

        X.append(windows)

        for s in starts:

            metadata.append({
                "sample_idx": sample_idx,
                "dataset": sample["dataset"],
                "block_id": sample["block_id"],
                "window_start": int(s)
            })

    X = np.concatenate(X, axis=0)
    return X, metadata

# =========================================================
# SAVE
# =========================================================

def save_pickle(obj, filename):

    with open(SAVE_DIR / filename, "wb") as f:
        pickle.dump(obj, f)


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    # -----------------------------------------------------
    # Parse datasets
    # -----------------------------------------------------

    overt_paths = parse_paths_overt(OVERT_DIR)

    mimed_paths = parse_paths_mimed(MIMED_DIR)

    print(f"Overt blocks: {len(overt_paths)}")
    print(f"Mimed blocks: {len(mimed_paths)}")


    # -----------------------------------------------------
    # Load sentence-level samples
    # -----------------------------------------------------

    overt_samples = load_sentence_samples(
        overt_paths
    )

    mimed_samples = load_sentence_samples(
        mimed_paths
    )

    print(f"Overt samples: {len(overt_samples)}")
    print(f"Mimed samples: {len(mimed_samples)}")


    # -----------------------------------------------------
    # Combine
    # -----------------------------------------------------

    all_samples = overt_samples + mimed_samples

    print(f"Total samples: {len(all_samples)}")


    # -----------------------------------------------------
    # Split
    # -----------------------------------------------------

    train_samples, val_samples, test_samples = split_samples(
        all_samples
    )
    print(f"Train samples: {len(train_samples)}")
    print(f"Val samples: {len(val_samples)}")
    print(f"Test samples: {len(test_samples)}")


    # -----------------------------------------------------
    # Create SSL windows ONLY from train
    # -----------------------------------------------------

    X_ssl_train, ssl_metadata = samples_to_ssl_windows(
        train_samples
    )

    print(f"SSL train windows: {X_ssl_train.shape}")


    # -----------------------------------------------------
    # Save sentence splits
    # -----------------------------------------------------

    save_pickle(train_samples, "train_samples.pkl")

    save_pickle(val_samples, "val_samples.pkl")

    save_pickle(test_samples, "test_samples.pkl")


    # -----------------------------------------------------
    # Save SSL train windows
    # -----------------------------------------------------

    save_pickle(X_ssl_train, "X_ssl_train.pkl")

    save_pickle(ssl_metadata, "ssl_metadata.pkl")


    print("Done!")