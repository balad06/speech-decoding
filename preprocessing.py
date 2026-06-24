'''
reads in .mat-files from Baltimore, goes through the pre-processing as described in the "A high-performance neuroprosthesis for speech decoding and avatar control"
-paper by Metzger et. al, and saves the results in a 'preprocessed'-folder as .csv files
'''

from scipy.io import loadmat
import numpy as np
import pandas as pd
import mne
from fractions import Fraction
from scipy.signal import resample_poly
from pathlib import Path
import scipy.signal as signal
from scipy.signal import remez, lfilter
from collections import deque
import scipy
import matplotlib.pyplot as plt
import bottleneck as bn
from typing import Callable, List, Optional, Tuple

# FIR filter function using Parks-McClellan algorithm
def fir_bandpass_filter(data, lowcut, highcut, fs, order=390):
    nyquist = 0.5 * fs
    bands = [0, lowcut - 5, lowcut, highcut, highcut + 5, nyquist]
    desired = [0, 1, 0]
    taps = remez(order + 1, bands, desired, fs=fs)
    return lfilter(taps, 1.0, data)

# FIR Hilbert approximation using Parks-McClellan
def fir_hilbert_transform(data, order=170):
    # Delay the signal by half the filter order (85 samples)
    delayed_real = np.roll(data, -order // 2)
    
    # Design a FIR filter to approximate the Hilbert transform using Parks-McClellan
    hilbert_taps = remez(order + 1, [0.05, 0.95], [1], type='hilbert', fs=2.0)
    hilbert_transform = lfilter(hilbert_taps, 1.0, data)
    
    # Construct the analytic signal
    analytic_signal = delayed_real + 1j * hilbert_transform
    
    # Compute the magnitude of the analytic signal
    return np.abs(analytic_signal)

# High-Gamma Analytic Amplitude Computation using Parks-McClellan filters
def compute_hga_features(data, fs):
    # Center frequencies for high-gamma bands
    center_frequencies = [72.0, 79.5, 87.8, 96.9, 107.0, 118.1, 130.4, 144.0]
    band_width = 5.0  # Half-width of each band
    
    hga_features = []
    
    print(center_frequencies)
    for center_freq in center_frequencies:
        print(center_freq)
        # Define the band-pass range
        lowcut = center_freq - band_width
        highcut = center_freq + band_width
        
        # Band-pass filter the signal using Parks-McClellan design
        filtered_signal = fir_bandpass_filter(data, lowcut, highcut, fs)
        
        # Compute analytic amplitude using FIR Hilbert transform
        analytic_amplitude = fir_hilbert_transform(filtered_signal)
        
        hga_features.append(analytic_amplitude)
    
    # Average analytic amplitude values across bands
    hga_features = np.mean(hga_features, axis=0)
    
    # Downsample to 200 Hz (every 5th sample if original fs = 1000 Hz)
    downsample_factor = fs // 200
    hga_features_downsampled = hga_features[:,::downsample_factor]
    
    return hga_features_downsampled

# Low-Frequency Signal Computation using Parks-McClellan low-pass filter
def compute_lfs_features(data, fs):
    # Apply a low-pass filter with 100 Hz cutoff using Parks-McClellan design
    nyquist = 0.5 * fs
    cutoff = 100
    transition_width = 10  # Define a 10 Hz transition width for sharpness
    bands = [0, cutoff, cutoff + transition_width, nyquist]
    desired = [1, 0]
    anti_alias_filter = remez(130 + 1, bands, desired, fs=fs)
    filtered_signal = lfilter(anti_alias_filter, 1.0, data)
    
    # Downsample to 200 Hz
    downsample_factor = fs // 200
    lfs_features = filtered_signal[:,::downsample_factor]
    
    return lfs_features

# Z-scoring with Welford's Method with artifact handling
class WelfordsZScore:
    def __init__(self, window_size):
        self.n = 0
        self.mean = 0.0
        self.m2 = 0.0
        self.window_size = window_size
        self.values = deque(maxlen=window_size)

    def update(self, new_value, ignore=False):
        if ignore:
            return (new_value - self.mean) / (np.sqrt(self.m2 / (self.n - 1)) if self.n > 1 else 1.0)

        # Update statistics with new value
        self.values.append(new_value)
        self.n += 1
        
        if self.n == 1:
            self.mean = new_value
            self.m2 = 0.0
        else:
            delta = new_value - self.mean
            self.mean += delta / self.n
            delta2 = new_value - self.mean
            self.m2 += delta * delta2

        # Compute z-score
        if self.n > 1:
            variance = self.m2 / (self.n - 1)
            stddev = np.sqrt(variance)
            return (new_value - self.mean) / stddev if stddev > 0 else 0.0
        return 0.0

class ZScoreNormalizer:
    """
    Utilizes the bottleneck library to compute the running mean and standard deviation of the data in C. Does not work
    online since the moving averages and moving standard deviations are only computed with respect to the current data.
    """
    def __init__(self, fs: int, temporal_context: int = 30, skip_first: int = 0):
        self.temporal_context = int(temporal_context * fs)
        self.skip_first = skip_first

    def __call__(self, data: np.ndarray) -> np.ndarray:
        m = bn.move_mean(data, self.temporal_context, axis=0, min_count=1)
        m = m[self.skip_first:]

        s = bn.move_std(data, self.temporal_context, axis=0, min_count=1)
        s = s[self.skip_first:]

        return np.divide(data[self.skip_first:] - m, s, out=np.zeros(data.shape, dtype=data.dtype), where=s!=0)

# Preprocessing Function
def preprocess_signals(data, fs,data_dir,date,block):
    # Compute HGA and LFS features
    print("computing HGA features")
    hga_features = compute_hga_features(data, fs)
    # plot_signals(hga_features.T, title="HGA features", sfreq=1000/6,save_dir=data_dir / "plots",
    # date=date,
    # block=block,
    # show=False   
# )
    print("computing LFS features")
    lfs_features = compute_lfs_features(data, fs)
    # plot_signals(lfs_features.T, title="LFS features", sfreq=1000/6,save_dir=data_dir / "plots",
    # date=date,
    # block=block,
    # show=False   
# )
    # Combine feature streams (time-synchronized)
    combined_features = np.vstack([hga_features, lfs_features]).T
    # plot_signals(combined_features, title="Combined features before Z normalisation", sfreq=1000/6,save_dir=data_dir / "plots",
    # date=date,
    # block=block,
    # show=False   
# )

    #alternative z-scoring
    zscore_processor = ZScoreNormalizer(fs=fs)
    zscored_features2 = zscore_processor(combined_features)
    return np.array(zscored_features2)

    # Z-score normalization using Welford’s method
    window_size = int(30 * 200)  # 30-second window at 200 Hz sampling rate
    print("z-scoring")
    zscore_processor = WelfordsZScore(window_size)
    
    zscored_features = []
    prev_valid_zscores = None  # Store the last valid z-score for replacement

    for feature_vector in combined_features:
        zscored_vector = [zscore_processor.update(f) for f in feature_vector]
        
        # Check for artifact: 32 or more features with |z-score| > 10
        if np.sum(np.abs(zscored_vector) > 10) >= 32:
            # Replace with the previous valid z-score values
            if prev_valid_zscores is not None:
                zscored_vector = prev_valid_zscores
            
            # Mark this time point as ignored for statistics update
            ignore = True
        else:
            ignore = False
            prev_valid_zscores = zscored_vector  # Update last valid values
        
        # Update the statistics while respecting the ignore flag
        zscored_vector = [zscore_processor.update(f, ignore) for f in feature_vector]
        
        zscored_features.append(zscored_vector)
    
    return np.array(zscored_features)




class SelectElectrodesFromBothGrids:
    """
    Feature selection covering the electrodes from both grids (ordered chan1, chan2, ..., chan64, chan65, chan66, ...)
    """
    def __init__(self, channel_names: List[str]):
        nb_channels = sum(1 for name in channel_names if name.startswith("chan"))
        self.grid_mapping = [channel_names.index(f"chan{i}") for i in np.arange(nb_channels) + 1]

    def __len__(self):
        return len(self.grid_mapping)

    def __call__(self, data):
        return data[:, self.grid_mapping]


class CommonAverageReferencing:
    """
    Subtract the global average within each electrode grid at each point in time from each electrode channel in that
    particular grid. Specified bad channels will not be included in computing the mean.
    Expects data to be in the form: T x E.
    """
    def __init__(self, exclude_channels: List[int], grids: List[np.ndarray], layout: np.ndarray):
        """
        :param exclude_channels: List of integer values (1 to 128) indicating which channels have been marked to be
        excluded from being used to be included in computing the global mean (e.g. bad channels)
        :param grids: List of 2D numpy arrays that specify the electrode alignment in each grid
        :param layout: List of integers that map each column in the data array to the channel in the grids list.
                       Example: [52, ...] if data has the 52nd channel in the first position.
        """
        self.grids = grids
        self.layout = layout

        # Construct the selection masks on where in the data to apply the CAR filtering.
        self.selection_masks_application = [np.isin(layout, grid) for grid in grids]

        # Construct the selection masks on where in the data to compute the global mean.
        self.selection_masks_computation = []
        for grid, mask_appl in zip(self.grids, self.selection_masks_application):
            mask_comp = mask_appl.copy()
            for excluded_channel in exclude_channels:
                if excluded_channel in grid:
                    mask_comp[np.argmax(layout == excluded_channel)] = False

            self.selection_masks_computation.append(mask_comp)

    def __call__(self, data: np.ndarray) -> np.ndarray:
        result = data.copy()
        for mask_comp, mask_appl in zip(self.selection_masks_computation, self.selection_masks_application):
            means_per_time_point = np.mean(data[:, mask_comp], axis=1).reshape((-1, 1))
            means_per_time_point = np.tile(means_per_time_point, reps=(1, np.count_nonzero(mask_appl)))
            result[:, mask_appl] = result[:, mask_appl] - means_per_time_point

        return result

    def __repr__(self):
        """
        CommonAverageReferencing: 2 grids
        Grid 0:
            mask_appl: [...]
            mask_comp: [...]

        Grid 1:
            mask_appl: [...]
            mask_comp: [...]
        """
        string_info = f"CommonAverageReferencing ({len(self.grids)} grids):\n"
        for i, (m_appl, m_comp) in enumerate(zip(self.selection_masks_application, self.selection_masks_computation)):
            string_info += f"Grid {i}\n"
            string_info += f"\tmask_appl: [{', '.join(map(str, self.layout[m_appl]))}]\n"
            string_info += f"\tmask_comp: [{', '.join(map(str, self.layout[m_comp]))}]\n"

        return string_info


#resamples data from sample rate 1 to sample rate 2
def resample(x, sr1, sr2, axis=0):
    '''sr1: target, sr2: source'''
    a, b = Fraction(sr1, sr2)._numerator, Fraction(sr1, sr2)._denominator
    return resample_poly(x, a, b, axis).astype(np.float32)

def normalize_l2(features,axis=1):
    """
    Normalize each timepoints' values to have an L2 norm of 1.
    """
    # Compute the L2 norm for each channel across all time steps
    l2_norms = np.linalg.norm(features, axis=axis, keepdims=True)  # L2 norm for each timepoint
    
    # Avoid division by zero: replace any zero norms with 1
    l2_norms[l2_norms == 0] = 1.0
    
    # Normalize each channel by dividing by its L2 norm
    normalized_features = features / l2_norms
    
    return normalized_features

def plot_signals(
    data,
    title="",
    n_channels=10,
    start=0,
    end=5000,
    sfreq=1000,
    save_dir=None,
    date=None,
    block=None,
    show=True
):
    """
    data: shape (time, channels)
    """

    plt.figure(figsize=(12, 6))
    time = np.arange(start, end) / sfreq

    for i in range(min(n_channels, data.shape[1])):
        plt.plot(time, data[start:end, i] + i * 5)

    plt.title(title)
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude (offset per channel)")
    plt.tight_layout()

    if save_dir is not None:
        save_path = Path(save_dir)

        if date is not None and block is not None:
            save_path = save_path / date / block

        save_path.mkdir(parents=True, exist_ok=True)

        safe_title = title.replace(" ", "_").replace("/", "_")

        filename = f"{safe_title}.png"
        full_path = save_path / filename

        plt.savefig(full_path, dpi=150)
        print(f"Saved plot to: {full_path}")

    if show:
        plt.show()
    else:
        plt.close()

if __name__ == '__main__':
    #TODO: put data_dir in config
    DEBUG=True
    data_dir = Path("/Fridge/users/bala/sentence_decoding/data/Keywords_overt")
    #dates = ["2024_09_05", "2024_09_03", "2024_09_06", "2024_09_10", "2024_09_12", "2024_09_26", "2024_09_27", "2024_10_01", "2024_10_03"] 

    print(data_dir)
    # for f in data_dir.rglob("*"):
        # print(f)
    for mat_file in sorted(data_dir.rglob("*.mat")):
        print(mat_file.parent.name)
        # do not touch preprocessed files
        if data_dir / "preprocessed" in mat_file.parents:
            continue

        # only do pre-processing if file not there already
        stem = mat_file.stem

        parts = stem.split("_")
        block = parts[2]           # R01
        date = "_".join(parts[3:]) # 2022_09_22
        print("Date:", date)
        print("Block:", block)

        # block = mat_file.stem[-3:]
        # if (data_dir / "preprocessed" / f"{date}_{block}.csv").is_file():
            # continue
        print(mat_file)
        # Preprocess data
        # lab_file = mat_file.with_name(f"{mat_file.stem}_trials.lab")
        # mat_file.with_suffix(".lab")
        loaded_data = loadmat(mat_file.as_posix(), simplify_cells=True)

        signal = loaded_data['signal']
        # labels = pd.read_csv(lab_file.as_posix(), sep='\t', names=["start", "stop", "sentence"])

        # calculate signal out of gains & offsets
        parms = loaded_data["parameters"]
        offsets = loaded_data["parameters"]["SourceChOffset"]["NumericValue"]
        gains = loaded_data["parameters"]["SourceChGain"]["NumericValue"]
        signal = signal * gains + offsets
        sampling_rate = loaded_data["parameters"]["SamplingRate"]["NumericValue"]
        channel_names = loaded_data["parameters"]["ChannelNames"]["Value"].tolist()[:-3]

        # remove other analog input channels
        signal = signal[:, :-3]
#         plot_signals(signal, title="Raw signal (after gain/offset)", sfreq=sampling_rate,save_dir=data_dir / "plots",
#     date=date,
#     block=block,
#     show=False   
# )
        # Creating an MNE Info object
        info = mne.create_info(
            ch_names=channel_names,
            ch_types=['ecog'] * signal.shape[1],  # Adjust this if your channels have different types
            sfreq=sampling_rate
        )

        # Create the Raw object
        raw = mne.io.RawArray(signal.T, info)

        # create & apply butterworth filter for 58-62 Hz & harmonics to remove line noise
        widths = np.arange(1, 4) * 4
        iir_params = dict(order=3, ftype='butter', phase='minimum', output='sos')
        low_freqs = np.arange(60, 181, 60) - widths / 2
        high_freqs = np.arange(60, 181, 60) + widths / 2
        for (l, h) in zip(low_freqs, high_freqs):
            raw.filter(l_freq=h, h_freq=l, method='iir', phase='forward', iir_params=iir_params)

        speech_sensitive = False #drop all channels that are not speech-sensitive
        if speech_sensitive:
            no_speech = ["chan" + str(i) for i in range(129) if i > 64 and i not in [67, 68, 69, 82]]
            raw = raw.drop_channels(no_speech)

        # Configure features
        electrode_selection = SelectElectrodesFromBothGrids(channel_names)  # Will re-order electrodes to ch01, ch02, ...
        raw_reordered = electrode_selection(raw.copy()._data.T)
#         plot_signals(raw.get_data().T, title="After line-noise filtering", sfreq=sampling_rate,save_dir=data_dir / "plots",
#     date=date,
#     block=block,
#     show=False   
# )
        # Specify grid layout for CAR
        speech_grid = np.flip(np.arange(64, dtype=np.int16).reshape((8, 8)) + 1, axis=0)  # Layout of lower grid
        motor_grid = np.flip(np.arange(64, dtype=np.int16).reshape((8, 8)) + 65, axis=0)  # Layout of upper grid
        layout = np.arange(128) + 1  # Electrode ordering
        car = CommonAverageReferencing(exclude_channels=[38, ], grids=[speech_grid, motor_grid], layout=layout)
        raw_car = car(raw_reordered)
        # #set 38 as a bad channel
        # raw.info["bads"].append('chan38')
#         plot_signals(raw_car, title="After CAR", sfreq=sampling_rate,save_dir=data_dir / "plots",
#     date=date,
#     block=block,
#     show=False   
# )
        # # apply common average reference to remove common noise and trends
        # raw, _ = mne.set_eeg_reference(raw.copy(), 'average')

        # downsample to 1 kHz
        raw_resampled = resample(raw_car.T, 1000, int(raw.info['sfreq']), axis=1)

        fs = 1000  # re-sampled sampling rate of the data
        preprocessed_data = preprocess_signals(raw_resampled, fs,data_dir,date,block)
        # downsample to 33.33 Hz
        preprocessed_data = scipy.signal.decimate(preprocessed_data.T, 6).T
#         plot_signals(preprocessed_data, title="Final preprocessed features", sfreq=1000/6,save_dir=data_dir / "plots",
#     date=date,
#     block=block,
#     show=False   
# )
        # normalize so L2-norm is 1 for every timestep
        # hga_features = preprocessed_data[:, :128]  # HGA for 128 channels
        # lfs_features = preprocessed_data[:, 128:]  # LFS for 128 channels

        # # Normalize HGA and LFS separately
        # hga_normalized = normalize_l2(hga_features)
        # lfs_normalized = normalize_l2(lfs_features)

        # # Combine back into a single matrix with normalized HGA and LFS
        # preprocessed_data = np.hstack([hga_normalized, lfs_normalized])

        # Visualize features
        # hga, lff = preprocessed_data [:, 0:128], preprocessed_data [:, 128::]
        # fig, (ax_hga, ax_lff, ax_wav) = plt.subplots(3, 1, sharex=True, height_ratios=[0.35, 0.35, 0.25])
        # ax_hga.imshow(hga.T, aspect="auto", origin="lower", vmin=0, vmax=3, cmap="Reds")  # Clip data for visualization
        # ax_hga.set_ylabel("Channels (HGA)")
        # ax_lff.imshow(lff.T, aspect="auto", origin="lower", cmap="PiYG", vmin=-3, vmax=3)
        # ax_lff.set_ylabel("Channels (LFS)")

        # audio = loaded_data["signal"][:, 128]
        # audio = audio * loaded_data["parameters"]["SourceChGain"]["NumericValue"][128]
        # code = loaded_data["states"]["StimulusCode"]
        # x = np.linspace(0, len(hga), len(audio))
        # ax_wav.plot(x, audio / np.max(audio), c="black", linewidth=1)
        # ax_wav.plot(x, code > 0, c="red", linewidth=1)
        # ax_wav.set_xlim(0, len(hga))

        # plt.tight_layout()
        # plt.show()


        # save preprocessed data
        output_path = data_dir / "preprocessed" / f"{date}_{block}.csv"
        output_path.parent.mkdir(parents=True, exist_ok=True)

        np.savetxt(output_path, preprocessed_data, delimiter=",", comments="")

        print("Preprocessed data shape:", preprocessed_data.shape)
        # if DEBUG==True:
            # break
