import argparse
import logging
import mne
import sys
import os
import numpy as np
from contextlib import contextmanager
from create_lab_files import MetzgerSentences
from scipy.io import loadmat, savemat
from typing import Optional, List


logger = logging.getLogger('tools:channel-inspector')


@contextmanager
def suppress_stdout():
    """
    Context manager for suppressing printing to stdout.
    """
    with open(os.devnull, 'w') as devnull:
        stdout = sys.stdout
        sys.stdout = devnull
        try:
            yield
        finally:
            sys.stdout = stdout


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


def inspect_channels(mat_filename: str, out_filename: Optional[str] = None, overwrite: bool = False,
                     ordered: Optional[bool] = False) -> None:
    mat = loadmat(mat_filename, simplify_cells=True)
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

    ch_types = ['eeg'] * len(channel_names)

    # Read stimuli
    stimuli = MetzgerSentences.extract_stimuli_values(mat)
    stimuli = {
        stim_code: stimulus for (stim_code, stimulus) in zip(range(1, len(stimuli) + 1), stimuli)
    }

    # Read stimulus code
    stimulus_codes = mat['states']['StimulusCode']
    experiment = MetzgerSentences(stimulus_codes, stimuli)
    trial_indices = experiment.get_trial_indices()

    trial_onsets = [start / fs for _, start, _ in trial_indices]
    trial_durations = [(stop - start) / fs for _, start, stop in trial_indices]
    trial_descriptions = [label for label, _, _ in trial_indices]

    with suppress_stdout():
        info = mne.create_info(ch_names=channel_names, sfreq=fs, ch_types=ch_types)
        raw = mne.io.RawArray(signals.T, info, verbose=0)

        if 'bad_channels' in mat.keys():
            if type(mat['bad_channels']) is int:
                raw.info['bads'] = [f"chan{mat['bad_channels']}"]

            elif type(mat['bad_channels']) is np.ndarray:
                raw.info['bads'] = [f"chan{v}" for v in mat['bad_channels']]

            else:
                logger.error(f"The data in bad channels is neither stored as an int or list of ints.")
                exit(-1)

            logger.info(f'detected the folowing bad channels in .mat file: {mat["bad_channels"]}.')

        trial_annot = mne.Annotations(onset=trial_onsets, duration=trial_durations, description=trial_descriptions)
        raw.set_annotations(trial_annot)
        raw.plot(bad_color='r', title='Channel Inspector', show=True, block=True, scalings='auto', duration=16, verbose=0)

    #automatic bad channel detection based on standard deviation
    from scipy.stats import zscore, norm
    import matplotlib.pyplot as plt
    signal = raw._data[0:128].copy()
    rmsvs = np.log(np.sqrt(np.mean(signal**2, axis=1)))
    norm_rms = zscore(rmsvs)
    ampl_p = 1 - norm.cdf(np.abs(norm_rms), loc=0, scale=1)
    ampl_ch = np.where(ampl_p < 0.05)[0] 
    print(ampl_ch+1)
    z_threshold = norm.ppf(1 - 0.05) 
    plt.bar(np.arange(1,129), norm_rms)
    plt.axhline(y=z_threshold, color='red', linestyle='--', label=f'p=0.05 ({z_threshold:.2f})')
    plt.axhline(y=-z_threshold, color='red', linestyle='--')
    plt.xlabel("Channel Index")
    plt.ylabel("Normalized RMS (Z-score)")
    plt.title("2025-01-21, Block 1")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.show()


    
    bad_channels = []
    for bad_channel in raw.info['bads']:
        bad_channel = str(bad_channel)
        if not bad_channel.startswith("chan"):
            logger.warning(f"Channel {bad_channel} got selected as bad channel but does not match the expected ECoG"
                           f"channel name convention. Skipping it.")
            continue

        bad_channels.append(int(bad_channel[4:]))

    bad_channels = sorted(bad_channels)
    logger.info(f'Selected bad channels: {bad_channels}')
    if not out_filename and overwrite:
        out_filename = mat_filename

    if out_filename:
        mat['bad_channels'] = bad_channels
        savemat(out_filename, mat)
        logger.info(f'Saved new .mat file with bad channels in {out_filename}.')


if __name__ == "__main__":
    # initialize logging handler
    logging.basicConfig(level=logging.INFO, format='[%(asctime)s] [%(name)-30s] [%(levelname)8s]: %(message)s',
                        datefmt='%d.%m.%y %H:%M:%S')

    parser = argparse.ArgumentParser(
        description='Inspect ECoG and analog channels of a .mat file. Can be used to identify bad channels and '
                    'annotating those found to be marked in the .mat file (by clicking on the channel name or '
                    'signal itself).'
    )

    parser.add_argument('mat', help='Path of the source .mat file.')
    parser.add_argument('--out', '-o', required=False, help='Path to the destination .mat file.')
    parser.add_argument('--norder', required=False, action='store_true', help='Natural ordering.')
    parser.add_argument('--overwrite', required=False, action='store_true',
                        help='If bad channels have already been defined in the .mat file, this flag can be set to '
                             'overwrite old bad channels in the same file.')
    args = parser.parse_args()
    overwrite = True if args.overwrite else False
    order = True if args.norder else False

    base_cmd = f'tools:channel-inspector {args.mat}'
    if args.out:
        base_cmd += f' {args.out}'

    if overwrite:
        base_cmd += ' --overwrite'

    if order:
        base_cmd += ' --norder'

    logger.info(base_cmd)
    inspect_channels(args.mat, args.out, overwrite=overwrite, ordered=order)
    logger.info('Finished inspecting channels.')
