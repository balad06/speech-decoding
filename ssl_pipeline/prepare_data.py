'''
reads in .csv-files as produced by preprocessing.py as well as the .lab-files from Baltimore, cuts into sentences, gets phonemes for these sentences,
saves labels & cut data
'''
import numpy as np
import pandas as pd
from g2p_en import G2p
from os.path import join
import pickle
from pathlib import Path
import re
import torch
import torch.nn as nn
from ssl_pipeline import Encoder
from pathlib import Path

def load_encoder(input_dim, device="cuda"):
    model = Encoder(input_dim=input_dim).to(device)
    SRC_DIR = Path(__file__).resolve().parent
    MODEL_PATH = SRC_DIR.parent / "models" /"encoder.pth"
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    return model
# def create_windows(data, window_size):
#     starts = np.arange(0, len(data) - window_size + 1, window_size)
#     windows = np.stack([data[s:s + window_size] for s in starts], axis=0)
#     return windows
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

    return windows
# def encode_sentence(segment, encoder, window_size, device):
#     windows = create_windows(segment, window_size)  # non-overlapping

#     X = torch.tensor(windows, dtype=torch.float32, device=device)

#     with torch.no_grad():
#         c = encoder.forward_sequence(X)

#     h = c.reshape(-1, c.shape[-1])

#     return h.cpu().numpy()
def encode_sentence(
    segment,
    encoder,
    window_size,
    stride,
    device
):
    windows = create_windows(
        segment,
        window_size,
        stride
    )

    X = torch.tensor(
        windows,
        dtype=torch.float32,
        device=device
    )

    with torch.no_grad():
        c = encoder.forward_sequence(X)

    h = c.reshape(-1, c.shape[-1])

    return h.cpu().numpy()
# def encode_sentence(segment, encoder, device):
#     X = torch.tensor(segment, dtype=torch.float32, device=device).unsqueeze(0)
#     # (1, T, C)

#     with torch.no_grad():
#         z = encoder.forward_sequence(X)  # (1, T, hidden)

#     return z.squeeze(0).cpu().numpy() 


def clean_labels(labels):
    """
    in : pandas dataframe of the labels
    out: 
    
    labels - the same dataframe, but the phone labels will have
        stress markings removed, and all commas will be removed. 
    all_ph - list of all the phonemes to make the encdoing dict.
    """

    newlabs= []
    all_ph = []
    for p in labels['ph_label']:
        pp_ = []
        for pp in p:
            if not ',' in pp:
                if pp == ' ':
                    pp_.append('|')
                else: 
                    pp_.append(pp)
        p = pp_
        newlabs.append([pp[:2] for pp in p if not p == ','])
        all_ph.extend([pp[:2] for pp in p if not p == ','])
    labels['ph_label'] = newlabs
    return labels, all_ph




all_sentences = []
all_tmin = []
all_tmax = []
all_data = []
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
#this can be used if you only want data from specific dates
#data_dir = "/Fridge/users/elena/Sentence_Decoding/data/Metzger2023Sentences/"
#dates = ["2024_09_05", "2024_09_03", "2024_09_06", "2024_09_10", "2024_09_12", "2024_09_26", "2024_09_27", "2024_10_01", "2024_10_03", "2024_11_05", 
 #        "2024_11_07",  "2024_11_08", "2024_11_15"] 
# for date in dates:
#     for i in (np.arange(16)+1):
#        if i < 10:
#            block = "00" + str(i)
#        else: 
#            block = "0" + str(i)
#        print(block)
#         preprocessed_file_name = data_dir + "preprocessed/" + date + "_Mimed_Block" + str(i) + ".csv" #_miguel
#         try:
#             neural_data = np.array(pd.read_csv(preprocessed_file_name))
#         except: 
#             print("Couldn't load:")
#             print(preprocessed_file_name)
#             continue
data_dir = Path("/Fridge/users/bala/sentence_decoding/data/Metzger2023Sentences/preprocessed/") #TODO: put data_dir in config
#collect all sentences, data and tmins/tmaxs
for csv_file in sorted(data_dir.rglob("*.csv")):
        date = csv_file.stem[0:10]
        try:
            block = int( re.search(r'Block(\d+)', csv_file.stem).group(1))
            if block < 10:
                block = "00" + str(block)
            else: 
               block = "0" + str(block)
            neural_data = np.array(pd.read_csv(csv_file))
        except:
            print("Couldn't load:")
            print(csv_file.stem)
            continue
        
        all_data.append(neural_data)
        label_file_name = str(data_dir.parent) + "/" + date + "/Metzger2023Sentences_Mimed_Block" + block + ".lab"
        label_df = pd.read_csv(label_file_name, sep="\t", header=None)
        all_tmin.append(np.array(label_df[0]))
        all_tmax.append(np.array(label_df[1]))
        all_sentences.append(list(label_df[2]))
        print(date)
        print(len(list(label_df[2])))

sentences = np.concatenate(all_sentences)
#get phoneme labels
g2p = G2p()
ph_labels = []
for sentence in sentences:
    out = g2p(sentence)
    ph_labels.append(out)
#get sentence lengths
lengths = np.concatenate(all_tmax) - np.concatenate(all_tmin) # +1
#make label-dataframe
d= {'ph_label': ph_labels, 'txt_label': sentences, 'length': lengths}
labels = pd.DataFrame(data=d)

#extract correct neural data
max_len = round(np.max(lengths)*33.33) #+1) #sampling rate is 33.33 Hz -> max_len in samples
speech_sensitive = False
all_latents = []
lengths = []
fs = 33.33

# if speech_sensitive:
    # X = np.zeros((len(sentences), max_len,68*2))
# else:
    # X = np.zeros((len(sentences), max_len, 128*2))

j = 0
fs = 33.33

window_size = round(2 * fs)   # 67 samples
stride = round(1 * fs)  
encoder=load_encoder(256)
for (i,neural_data) in enumerate(all_data):
    tmins = all_tmin[i]
    for tmin in tmins:
        segment = neural_data[
    round(tmin * 33.33) : round(tmin * 33.33) + max_len
]

        latents = encode_sentence(
    segment,
    encoder,
    window_size,
    stride,
    device=DEVICE
)

        all_latents.append(latents)
        lengths.append(len(latents))
        j += 1
#save this data
max_len = max(lengths)
latent_dim = all_latents[0].shape[1]

X = np.zeros((len(all_latents), max_len, latent_dim))

for i, lat in enumerate(all_latents):
    X[i, :len(lat)] = lat
print(X.shape)

save_file_name = str(data_dir) + "/all_prepared_data.csv" 
np.savetxt(save_file_name, X.reshape(X.shape[0],X.shape[1]*X.shape[2]), delimiter=",",comments='') 

#preprocess phoneme data
all_labs = set(labels['txt_label'].values)

all_words = []
for a in all_labs:
    all_words.extend(a.split(' '))
print('vocab size', len(set(all_words)), 'words')

assert len(X) == len(labels)
labels, all_ph = clean_labels(labels)
phone_enc  = {v:k for k,v in enumerate(sorted([a for a in list(set(all_ph)) if not a == '|']))}
# Here we're building a lexicon. Basically we just want to say how each word is pronounced
lex = {}
for k,v in zip(labels['txt_label'], labels['ph_label']):
    if not '|' in v:
        lex[k] = ' '.join(v) + ' |'
    else: 
        v  = '_'.join(v)
        v = v.split('|')
        for kk, vv in zip(k.split(' '), v):
            vv = vv.replace('_', ' ').strip() + ' |'
            if not kk == '':
                lex[kk] = vv
strings = []
for k, v in lex.items():
    string = k + ' ' + v
    strings.append(string)

strings =  [s for s in strings if len(s) > 3]
f = open(join(data_dir.parent, "for_ctc/lexicon_phrases.txt"), "w") 
f.writelines([s+ '\n' for s in strings])
f.close()

print('example lexicon items')
for s in strings[:5]:
    print(s)
print('vocabulary size:', len(strings))

tokens = ['-', '|'] + list(phone_enc.keys())
with open(join(data_dir.parent, 'for_ctc/tokens_phrases.txt'), 'w') as f: 
    f.writelines([t + '\n' for t in tokens])
#save labels
save_file_name = str(data_dir) + "/all_prepared_labels.csv" 
labels.to_csv(save_file_name)
#save tokens
with open(join(data_dir.parent, "for_ctc/tokens.pkl"), "wb") as file:
    pickle.dump(tokens,file)



