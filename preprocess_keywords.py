from scipy.io import loadmat
from pathlib import Path
import numpy as np

data_dir = Path("/Fridge/users/bala/sentence_decoding/data/Keywords_overt")

for mat_file in sorted(data_dir.rglob("*.mat")):

    if "preprocessed" in str(mat_file):
        continue

    print("\n", "="*80)
    print(mat_file.name)

    loaded = loadmat(mat_file, simplify_cells=True)

    print("Keys:")
    print(loaded.keys())

    signal = loaded["signal"]

    print("Signal shape:", signal.shape)

    parms = loaded["parameters"]

    fs = parms["SamplingRate"]["NumericValue"]

    print("Sampling rate:", fs)

    print("Channel names:", len(parms["ChannelNames"]["Value"]))

    if "states" in loaded:
        print("State keys:", loaded["states"].keys())
    total_samples = 0
    durations = []

    for mat_file in sorted(data_dir.rglob("*.mat")):

        loaded = loadmat(mat_file, simplify_cells=True)

        signal = loaded["signal"]

        fs = loaded["parameters"]["SamplingRate"]["NumericValue"]

        duration = signal.shape[0] / fs

        durations.append(duration)

        total_samples += signal.shape[0]

    print("Number of blocks:", len(durations))
    print("Min duration:", np.min(durations))
    print("Max duration:", np.max(durations))
    print("Mean duration:", np.mean(durations))
    print("Total hours:", total_samples / fs / 3600)
    break 