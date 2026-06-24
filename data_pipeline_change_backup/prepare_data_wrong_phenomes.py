'''
reads in sentence samples from a pickle file,
gets phonemes for these sentences,
encodes neural data with SSL encoder,
saves labels & cut data

Run separately for:
- train_samples.pkl
- val_samples.pkl
- test_samples.pkl
'''

import numpy as np
import pandas as pd
from g2p_en import G2p
from os.path import join
import pickle
from pathlib import Path
import torch
from ssl_pipeline import Encoder


# -----------------------------
# CONFIG
# -----------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

PREPARED_DIR = Path(
    "/Fridge/users/bala/sentence_decoding/data/prepared_ssl_decoder_data"
)
OUTPUT_DIR= Path("/Fridge/users/bala/sentence_decoding/data/prepared_ssl_decoder_data/decoder_input")

INPUT_PICKLE = PREPARED_DIR / "test_samples.pkl"
OUTPUT_NAME = "test"

FS = 33.33
WINDOW_SEC = 2
WINDOW_SIZE = round(WINDOW_SEC * FS)


# -----------------------------
# MODEL LOADING
# -----------------------------
def load_encoder(input_dim, device="cuda"):
    model = Encoder(input_dim=input_dim).to(device)

    SRC_DIR = Path(__file__).resolve().parent
    MODEL_PATH = SRC_DIR.parent / "models" / "encoder.pth"

    model.load_state_dict(
        torch.load(MODEL_PATH, map_location=device)
    )

    model.eval()
    return model


# -----------------------------
# WINDOWING
# -----------------------------
def create_windows(data, window_size):
    starts = np.arange(
        0,
        len(data) - window_size + 1,
        window_size
    )

    windows = np.stack(
        [data[s:s + window_size] for s in starts],
        axis=0
    )

    return windows


# -----------------------------
# ENCODING
# -----------------------------
def encode_sentence(segment, encoder, window_size, device):
    windows = create_windows(
        segment,
        window_size
    )

    X = torch.tensor(
        windows,
        dtype=torch.float32,
        device=device
    )

    with torch.no_grad():
        h = encoder.forward_sequence(X)

    # flatten time across windows
    h = h.reshape(-1, h.shape[-1])

    return h.cpu().numpy()


# -----------------------------
# LABEL CLEANING
# -----------------------------
def clean_labels(labels):
    """
    Removes stress markers and commas.
    """

    newlabs = []
    all_ph = []

    for p in labels['ph_label']:

        pp_ = []

        for pp in p:

            if ',' not in pp:

                if pp == ' ':
                    pp_.append('|')
                else:
                    pp_.append(pp)

        p = pp_

        newlabs.append(
            [pp[:2] for pp in p if pp != ',']
        )

        all_ph.extend(
            [pp[:2] for pp in p if pp != ',']
        )

    labels['ph_label'] = newlabs

    return labels, all_ph


# -----------------------------
# LOAD PICKLE
# -----------------------------
def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


# -----------------------------
# MAIN
# -----------------------------
if __name__ == "__main__":

    print(f"Loading: {INPUT_PICKLE}")

    samples = load_pickle(INPUT_PICKLE)

    print(f"Loaded {len(samples)} samples")

    # -----------------------------
    # COLLECT SENTENCES + DATA
    # -----------------------------
    all_sentences = []
    all_data = []
    all_tmin = []
    all_tmax = []

    for sample in samples:

        all_sentences.append(sample["sentence"])
        all_data.append(sample["neural"])
        all_tmin.append(sample["start_sec"])
        all_tmax.append(sample["stop_sec"])

    sentences = np.array(all_sentences)

    # -----------------------------
    # PHONEMES
    # -----------------------------
    print("Generating phonemes...")

    g2p = G2p()

    ph_labels = []

    for sentence in sentences:
        out = g2p(sentence)
        ph_labels.append(out)

    # -----------------------------
    # SENTENCE LENGTHS
    # -----------------------------
    lengths = np.array(all_tmax) - np.array(all_tmin)

    # -----------------------------
    # LABEL DATAFRAME
    # -----------------------------
    d = {
        'ph_label': ph_labels,
        'txt_label': sentences,
        'length': lengths
    }

    labels = pd.DataFrame(data=d)

    # -----------------------------
    # EXTRACT LATENTS
    # -----------------------------
    max_len = round(np.max(lengths) * FS)

    all_latents = []
    latent_lengths = []

    input_dim = all_data[0].shape[1]

    encoder = load_encoder(
        input_dim=input_dim,
        device=DEVICE
    )

    print("Encoding sentences...")

    for neural_data in all_data:

        segment = neural_data[:max_len]

        latents = encode_sentence(
            segment,
            encoder,
            WINDOW_SIZE,
            device=DEVICE
        )

        all_latents.append(latents)
        latent_lengths.append(len(latents))
    latent_lengths = np.array(latent_lengths)

    np.save(
        OUTPUT_DIR / f"{OUTPUT_NAME}_latent_lengths.npy",
        latent_lengths
    )

    print("Saved latent lengths")
    # -----------------------------
    # SAVE LATENT ARRAY
    # -----------------------------
    max_latent_len = max(latent_lengths)

    latent_dim = all_latents[0].shape[1]

    X = np.zeros(
        (
            len(all_latents),
            max_latent_len,
            latent_dim
        )
    )

    for i, lat in enumerate(all_latents):
        X[i, :len(lat)] = lat

    print("Latent tensor shape:")
    print(X.shape)

    # -----------------------------
    # SAVE DATA
    # -----------------------------
    save_file_name = (
        OUTPUT_DIR /
        f"{OUTPUT_NAME}_prepared_data.csv"
    )

    np.savetxt(
        save_file_name,
        X.reshape(
            X.shape[0],
            X.shape[1] * X.shape[2]
        ),
        delimiter=",",
        comments=''
    )

    print(f"Saved latent data: {save_file_name}")

    # -----------------------------
    # VOCAB
    # -----------------------------
    all_labs = set(labels['txt_label'].values)

    all_words = []

    for a in all_labs:
        all_words.extend(a.split(' '))

    print(
        'vocab size',
        len(set(all_words)),
        'words'
    )

    assert len(X) == len(labels)

    # -----------------------------
    # CLEAN PH LABELS
    # -----------------------------
    labels, all_ph = clean_labels(labels)

    phone_enc = {
        v: k for k, v in enumerate(
            sorted(
                [
                    a for a in list(set(all_ph))
                    if a != '|'
                ]
            )
        )
    }

    # -----------------------------
    # BUILD LEXICON
    # -----------------------------
    lex = {}

    for k, v in zip(
        labels['txt_label'],
        labels['ph_label']
    ):

        if '|' not in v:

            lex[k] = ' '.join(v) + ' |'

        else:

            v = '_'.join(v)
            v = v.split('|')

            for kk, vv in zip(k.split(' '), v):

                vv = (
                    vv.replace('_', ' ').strip()
                    + ' |'
                )

                if kk != '':
                    lex[kk] = vv

    strings = []

    for k, v in lex.items():

        string = k + ' ' + v
        strings.append(string)

    strings = [s for s in strings if len(s) > 3]

    # -----------------------------
    # SAVE LEXICON
    # -----------------------------
    lexicon_file = (
        OUTPUT_DIR /
        f"lexicon_{OUTPUT_NAME}.txt"
    )

    with open(lexicon_file, "w") as f:
        f.writelines([s + '\n' for s in strings])

    print('example lexicon items')

    for s in strings[:5]:
        print(s)

    print('vocabulary size:', len(strings))

    # -----------------------------
    # TOKENS
    # -----------------------------
    tokens = ['-', '|'] + list(phone_enc.keys())

    tokens_txt_file = (
        OUTPUT_DIR /
        f"tokens_{OUTPUT_NAME}.txt"
    )

    with open(tokens_txt_file, 'w') as f:
        f.writelines([t + '\n' for t in tokens])

    # -----------------------------
    # SAVE LABELS
    # -----------------------------
    labels_file = (
        OUTPUT_DIR /
        f"{OUTPUT_NAME}_prepared_labels.csv"
    )

    labels.to_csv(labels_file)

    print(f"Saved labels: {labels_file}")

    # -----------------------------
    # SAVE TOKENS PKL
    # -----------------------------
    tokens_pkl_file = (
        OUTPUT_DIR /
        f"tokens_{OUTPUT_NAME}.pkl"
    )

    with open(tokens_pkl_file, "wb") as file:
        pickle.dump(tokens, file)

