import argparse
import logging
import numpy as np
from scipy.io import loadmat
from pathlib import Path
from typing import Dict, List, Tuple, Union


logger = logging.getLogger('tools:create-lab-files')


class MetzgerSentences:
    """
    Patient is miming sentences displayed for a short period of time on the screen.
    """
    def __init__(self, stimulus_code: np.ndarray, stimuli: Union[Dict[int, str], List[str]]):
        self.stimulus_code = stimulus_code
        self.stimuli = stimuli

        # Infer stimuli dict from the positions in the list, starting at index 1 to reserve 0 for not being a stimuli.
        if isinstance(self.stimuli, list):
            self.stimuli = {(index + 1): item for index, item in enumerate(self.stimuli)}

    def get_trial_indices(self) -> List[Tuple[str, int, int]]:
        # .mat files may contain more stimuli than trials since they are exported in groups of ten, resulting in 300
        # stimuli per .mat file, were each mat file only contains 30 trials.
        actual_stimuli = np.unique(self.stimulus_code).tolist()[1:]

        trials = []
        for stimulus_code in actual_stimuli:
            label = self.stimuli[stimulus_code]
            (start, stop) = np.where(stimulus_code == self.stimulus_code)[0][[0, -1]]
            stop += 1  # Make last index be exclusive
            trials.append((label, start, stop))

        return trials

    def get_stimuli_indices(self) -> List[Tuple[str, int, int]]:
        return self.get_trial_indices()

    @staticmethod
    def extract_stimuli_values(mat: dict) -> List[str]:
        """
        Helper function to extract stimuli values from a loaded .mat file.
        """
        return mat['parameters']['Stimuli']['Value'][0].tolist()

    @staticmethod
    def trial_indices_to_lab(filename: str, trial_indices: List[Tuple[str, int, int]], fs: int):
        with open(filename, 'w') as f:
            for label, start, stop in trial_indices:
                f.write(f'{start / fs:.03f}\t{stop / fs:.03f}\t{label}\n')

    def __repr__(self):
        return (f'MetzgerSentences(len: {len(self.stimulus_code)} samples, '
                f'containing {len(self.get_trial_indices())} trials out of {len(self.stimuli)} stimuli)')


def generate_label_files(mat_filename: Path, out_dir: Path) -> None:
    filenames = mat_filename.glob('*.mat') if mat_filename.is_dir() else [mat_filename, ]
    for filepath in sorted(filenames):
        mat = loadmat(filepath.as_posix(), simplify_cells=True)
        fs = mat['parameters']['SamplingRate']['NumericValue']
        stimulus_code = mat['states']['StimulusCode']
        stimuli = MetzgerSentences.extract_stimuli_values(mat)

        experiment = MetzgerSentences(stimulus_code=stimulus_code, stimuli=stimuli)
        logger.info(f'Found {experiment}.')

        trials = experiment.get_trial_indices()
        output_path = out_dir / filepath.with_suffix(".lab").name
        MetzgerSentences.trial_indices_to_lab(output_path.as_posix(), trials, fs)
        logger.info(f'Trials label file written to: {output_path.as_posix()}')


if __name__ == "__main__":
    # initialize logging handler
    logging.basicConfig(level=logging.INFO, format='[%(asctime)s] [%(name)-30s] [%(levelname)8s]: %(message)s',
                        datefmt='%d.%m.%y %H:%M:%S')

    parser = argparse.ArgumentParser(description='Create label files for the specified .mat files.')
    parser.add_argument('mat', help='Path of the source .mat file or a folder containing .mat files.')
    parser.add_argument('out_dir', help='Path to the directory on where to store the .lab files.')
    args = parser.parse_args()

    logger.info(f'tools:create-lab-files {args.mat} {args.out_dir}')
    generate_label_files(Path(args.mat), Path(args.out_dir))
    logger.info('Finished creating label files.')
