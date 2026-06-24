import numpy as np
import pandas as pd
import os
from torchaudio.models.decoder import ctc_decoder
from torchaudio.functional import edit_distance
from os.path import join
import pickle
import copy
import torch
from decoding_model import train,data_loading_utilities
from decoding_model.train.ctc_decoding import GreedyCTCDecoder
from decoding_model.data_loading_utilities.torch_ctc_loaders import CTCDataset, Jitter, Blackout, AdditiveNoise, LevelChannelNoise, ScaleAugment
from torchvision import transforms
from decoding_model.train.ctc_aux_loss_trainer import train_loop
from decoding_model.modelsdecoding.cnn_rnn_w_aux import AUXCnnRnnClassifier
from decoding_model.data_loading_utilities.torch_ctc_loaders import CTCDataset_Wordct
from torch.utils.data import DataLoader, TensorDataset
from decoding_model.train.eval_script import test_ensemble
from decoding_model.train.sim_early_stop import test_ensemble_wpm
import decoding_model.wandb
import argparse
import csv

def normalize(x, axis=-1, order=2):
    """Normalizes a Numpy array.
    Args:
        x: Numpy array to normalize.
        axis: axis along which to normalize.
        
        order: Normalization order (e.g. `order=2` for L2 norm).
    Returns:
        A normalized copy of the array.
    """
    l2 = np.atleast_1d(np.linalg.norm(x, order, axis))
    l2[l2 == 0] = 1
    return x / np.expand_dims(l2, axis)

#parser = argparse.ArgumentParser()
#args = vars(parser.parse_args('--jitter_amt 1 --chan_noise .0 --weight_decay 1e-05 --LM_WEIGHT 4 --train_amt 1 --hidden_dim 500 --ks 4 --dropout 0.4 --num_layers 3 --eval_set 1 --decimation 6 --word_ct_weight 0.0 --clipamt .0001 --winstart -0.5 --normalization_strategy norm_times'.split()))
#wandb.init(project='pub_code')

####################load and prepare data##########################
# Load data
# data_dir = "/Fridge/users/bala/sentence_decoding/data/Metzger2023Sentences/"
lmspath="/Fridge/users/bala/sentence_decoding/"
# X = np.loadtxt(os.path.join(data_dir, 'preprocessed/all_prepared_data.csv'),delimiter=',') # _miguel _long
# speech_sensitive = False
# if speech_sensitive:
#     X = X.reshape((X.shape[0], -1, 68*2)) #could only store in 2D, re-shape to 3D here
# else:
#     X = X.reshape((X.shape[0], -1, 64)) #could only store in 2D, re-shape to 3D here
#################### LOAD PREPARED DATA ##########################

prepared_dir = "/Fridge/users/bala/sentence_decoding/data/prepared_ssl_decoder_data/decoder_input"
lmspath = "/Fridge/users/bala/sentence_decoding/"

speech_sensitive = False

if speech_sensitive:
    latent_dim = 68 * 2
else:
    latent_dim = 64


# =========================================================
# LOAD DATA
# =========================================================

X_train = np.loadtxt(
    os.path.join(prepared_dir, "train_prepared_data.csv"),
    delimiter=","
)

X_val = np.loadtxt(
    os.path.join(prepared_dir, "val_prepared_data.csv"),
    delimiter=","
)

X_test = np.loadtxt(
    os.path.join(prepared_dir, "test_prepared_data.csv"),
    delimiter=","
)


X_train = X_train.reshape(
    (X_train.shape[0], -1, latent_dim)
)

X_val = X_val.reshape(
    (X_val.shape[0], -1, latent_dim)
)

X_test = X_test.reshape(
    (X_test.shape[0], -1, latent_dim)
)


# =========================================================
# NORMALIZE
# =========================================================

X_train = normalize(X_train)
X_val = normalize(X_val)
X_test = normalize(X_test)

# optional augmentation noise
X_train += 0.02 * np.random.randn(*X_train.shape)


# =========================================================
# LOAD LABELS
# =========================================================

labels_train = pd.read_csv(
    os.path.join(prepared_dir, "train_prepared_labels.csv")
)

labels_val = pd.read_csv(
    os.path.join(prepared_dir, "val_prepared_labels.csv")
)

labels_test = pd.read_csv(
    os.path.join(prepared_dir, "test_prepared_labels.csv")
)


# =========================================================
# LOAD TOKENS
# =========================================================

with open(join(prepared_dir, "for_ctc/tokens.pkl"), "rb") as file:
    tokens = pickle.load(file)

enc_final = {v:k for k,v in enumerate(tokens)}


############################set up decoders##############################
# Set up a beam search decoder. Will take a second the first time. 
beam_search_decoder= ctc_decoder(
    lexicon = join(prepared_dir, 'for_ctc/lexicon_phrases.txt'), 
    tokens = join(prepared_dir, 'for_ctc/tokens_phrases.txt'),
    lm =join(lmspath, 'custom_lms/full_corpus_lm_3_abs_slm.binary'), #TODO: change, use a different LM later? 
    nbest=3,
    beam_size=100, #args['beam_width'],
    lm_weight=4, #TODO: in config
    word_score=-.26, #TODO: in config
    sil_token = '|', 
    unk_word = '<unk>',
)

greedy_decoder = GreedyCTCDecoder(tokens)
greedy = GreedyCTCDecoder(labels=list(enc_final.keys()))


######################### TARGET PREPARATION ############################

def prepare_targets(labels_df):

    y_final = []

    for t, targ in zip(
        labels_df['txt_label'],
        labels_df['ph_label']
    ):

        targ = eval(targ)

        cur_y = [enc_final['|']]

        for ph in targ:
            cur_y.append(enc_final[ph])

        cur_y.append(enc_final['|'])

        y_final.append(cur_y)

    y_final_ = -1 * np.ones(
        (len(y_final), np.max([len(y) for y in y_final]))
    )

    targ_lengths = []

    for k, y in enumerate(y_final):

        y_final_[k, :len(y)] = np.array(y)
        targ_lengths.append(len(y))

    targ_lengths = np.array(targ_lengths)

    # lens = [
    #     round(l * 33.33)
    #     for l in labels_df['length']
    # ]

    # lens = np.array(lens)

    return y_final_, targ_lengths


Y_train, outlens_train  = prepare_targets(labels_train)
Y_val, outlens_val = prepare_targets(labels_val)
Y_test, outlens_test = prepare_targets(labels_test)

lens_train = np.load(
    os.path.join(
        prepared_dir,
        "train_latent_lengths.npy"
    )
)

lens_val = np.load(
    os.path.join(
        prepared_dir,
        "val_latent_lengths.npy"
    )
)

lens_test = np.load(
    os.path.join(
        prepared_dir,
        "test_latent_lengths.npy"
    )
)
######################## WORD TARGETS ############################

def get_word_targets(labels_df):

    word_targets = []

    for l in labels_df['txt_label'].values:
        word_targets.append(len(l.split(' ')))

    return np.array(word_targets)


word_targs_train = get_word_targets(labels_train)
word_targs_val = get_word_targets(labels_val)
word_targs_test = get_word_targets(labels_test)

n_wordtarg = max(
    word_targs_train.max(),
    word_targs_val.max(),
    word_targs_test.max()
)


######################## DATASETS ############################

inds_train = np.arange(len(X_train))
inds_val = np.arange(len(X_val))
inds_test = np.arange(len(X_test))


train_dset = CTCDataset_Wordct(
    X_train,
    Y_train,
    lens_train,
    outlens_train,
    inds_train,
    word_targs_train
)

val_dset = CTCDataset_Wordct(
    X_val,
    Y_val,
    lens_val,
    outlens_val,
    inds_val,
    word_targs_val
)

test_dset = CTCDataset_Wordct(
    X_test,
    Y_test,
    lens_test,
    outlens_test,
    inds_test,
    word_targs_test
)


######################## DATALOADERS ############################

train_loader = DataLoader(
    train_dset,
    batch_size=64,
    shuffle=True
)

val_loader = DataLoader(
    val_dset,
    batch_size=min(64, len(X_val)),
    shuffle=False
)

test_loader = DataLoader(
    test_dset,
    batch_size=min(64, len(X_test)),
    shuffle=False
)


# final realtime loader
final_loader = DataLoader(
    test_dset,
    batch_size=64,
    shuffle=False
)


######################## GT TEXT ############################

gt_text = labels_test['txt_label'].values
# final_loader = DataLoader(final_dset, batch_size=64, shuffle=False) ##TODO: config args['bs']
    
############################### Initialize the model########################
torch.manual_seed(129)
torch.cuda.manual_seed(129)
device = 'cuda'
if not False: #TODO: config args['feedforward']
    if not None is None: #TODO: args['pretrained'] 
        n_targ =  40 #TODO: config args['ndense']
    else: 
        n_targ=len((enc_final))


    if 'cnnrnn' == 'cnnrnn': #TODO: config args['model_type'], args['hidden_dim'], args['ks'], args['num_layers'], args['dropout']
        model = AUXCnnRnnClassifier(rnn_dim=320, KS= 3, 
                                         num_layers= 2,
                                         dropout=0.25, n_targ=n_targ,
                                  bidirectional=True, in_channels=X_train.shape[-1], nword_targ=n_wordtarg+1) 

#wandb.log({
#    'n_targ':len((enc_final)),
#    'in_channels':X_tr.shape[-1]
#})
print('n_targ',len(enc_final))
print('in_channels', X_train.shape[-1])

weight_decay = 1e-05 #TODO: config args['weight_decay']
if weight_decay is None:
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3) #TODO: config args['lr']
else: 
    optimizer = torch.optim.AdamW(model.parameters(), lr = 1e-3,  weight_decay=weight_decay) #TODO: config args['lr'] 1e-3

 #TODO: config args['lr'] 1e-3


# Optionally load a pre-trained model here.
load_model = False
# if load_model:

#     #don't load weights from first layer -> TODO: remove again?
#     #checkpoint = torch.load("/Fridge/users/elena/Sentence_Decoding/results/T15/trained_model.pth", weights_only = True, map_location="cpu")
#     model.load_state_dict(torch.load("/Fridge/users/elena/Sentence_Decoding/results_new_params/trained_model.pth", weights_only = True))
#     #filtered_checkpoint = {k: v for k, v in checkpoint.items() if "preprocessing_conv" not in k}
#     #model.load_state_dict(filtered_checkpoint, strict = False)
#     model = model.to(device)
#     # is quite helpful here and will lower the word error rate. 
#     beam_search_decoder_final = ctc_decoder(
#         lexicon = join(data_dir, 'for_ctc/lexicon_phrases.txt'), #_small
#         tokens = join(data_dir, 'for_ctc/tokens_phrases.txt'), #_small
#         lm =join(lmspath, 'custom_lms/full_corpus_lm_5_abs_slm.binary'),
#         nbest=3,
#         beam_size=3000,
#         lm_weight=4.5,
#         word_score=-.26,
#         sil_token = '|', 
#         unk_word = '<unk>')

#     # Now we load in the final realtime test blocks. 
#     # We need to set the batch size to be 1 to get wpms
#     final_loader = DataLoader(final_dset, batch_size=1, shuffle=False)
#     realtime_test_results = test_ensemble(model, final_loader, greedy, beam_search_decoder_final, gt_text, tokens, wandb_name = 'rt_', realtime_eval=True)
#     wers = realtime_test_results[5]
#     pers = realtime_test_results[6]
#     print(np.mean(pers))
#     print(np.mean(wers))
#     train_loader2 = DataLoader(train_dset, batch_size=1, shuffle=False)
#     res2 = test_ensemble(model,train_loader2, greedy, beam_search_decoder_final, gt_text, tokens, wandb_name = 'rt_', realtime_eval=True)
#     wers2 = res2[5]
#     print(np.mean(wers2))
#     print(np.mean(wers2))


model = model.to(device)


#set up logging file
# Path to the file where stats will be logged
log_file = "/Fridge/users/bala/sentence_decoding/results_w_mimed/training_test_log.csv"

# Initialize the log file if it doesn't exist
if not os.path.exists(log_file):
    with open(log_file, 'w', newline='') as f:
        writer = csv.writer(f)
        # Write header
        writer.writerow(['epoch', 'tr_loss', 'te_loss', 'wer', 'cer', 'per', 'patience_ctr', 'best_wer'])

####################################### Train the model ##########################
# Now we run the train loop. It will train up the model. 
# Every three epochs, it will check in on the model performance and see how it's doing 
# Training takes about 1.5-2 hours on an NVIDIA TITAN V GPU
model =train_loop(model, train_loader,
                val_loader, 
                  optimizer,
                device, gt_text, greedy, beam_search_decoder, tokens, start_eval=0, patience=20,
                 wandb_log=False, csv_log = True, log_file = log_file,
                 checkpoint_dir=None, printall=False, wordloss_weight=0.0, clipamt = 0.0001, #TODO: wandb_log = True
                 max_epochs=200) #TODO: args['checkpoint_dir'], args['printall'], config args['word_ct_weight'], args['clipamt']

# Currently we only use one fold for model dev. 

#from train.eval_script import test_ensemble
torch.save(model.state_dict(), "/Fridge/users/bala/sentence_decoding/results_w_mimed/trained_model.pth")
