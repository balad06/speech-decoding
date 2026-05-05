#plots how often across block channels are outliers
from scipy.io import loadmat
from pathlib import Path
import numpy as np
from scipy.stats import zscore, norm
import matplotlib.pyplot as plt
from typing import Optional, List

class SelectAllChannels:
    """
    Feature selection covering the electrodes (including the analog channels) from both grids.
    """
    def __init__(self, channel_names: List[str]):
        n_channels = sum(1 for name in channel_names if name.startswith("chan"))
        self.grid_mapping = [channel_names.index(f"chan{i}") for i in np.arange(n_channels) + 1] + [128, 129, 130]

    def __len__(self):
        return len(self.grid_mapping)

    def __call__(self, data):
        return data[:, self.grid_mapping]
    
data_dir = Path("/Fridge/users/elena/Sentence_Decoding/data/Metzger2023Sentences/")
ordered = True

n_outlier = np.zeros(128)
i = 0
for mat_file in sorted(data_dir.rglob("*.mat")):
    print(mat_file)
    mat = loadmat(mat_file, simplify_cells=True)
    channel_names = mat['parameters']['ChannelNames']['Value'].tolist()
    fs = mat['parameters']['SamplingRate']['NumericValue']
    signals = mat['signal']
    gain = mat['parameters']['SourceChGain']['NumericValue'].astype(np.float32)
    signals = signals * gain

    if ordered:
        channel_selection = SelectAllChannels(channel_names=channel_names)
        signals = channel_selection(signals)
        channel_names_tmp = np.array(channel_names).reshape((1, len(channel_names)))
        channel_names_tmp = channel_selection(channel_names_tmp).flatten()
        channel_names = channel_names_tmp.tolist()

        
    signal = signals.T[0:128]
    rmsvs = np.log(np.sqrt(np.mean(signal**2, axis=1)))
    norm_rms = zscore(rmsvs)
    ampl_p = 1 - norm.cdf(np.abs(norm_rms), loc=0, scale=1)
    ampl_ch = np.where(ampl_p < 0.05)[0] 
    n_outlier[ampl_ch] += 1
    i += 1
n_outlier
plt.bar(np.arange(128)+1, n_outlier, color='red')
plt.title("Channel classified as outlier across 153 Blocks")
plt.xlabel("Channel")
plt.ylabel("# of times outlier")
plt.show()