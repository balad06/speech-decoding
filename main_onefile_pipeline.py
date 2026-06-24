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
import matplotlib.pyplot as plt

from ssl_pipeline.ssl_pipeline import Encoder,VectorQuantizer,WindowDataset,sequence_contrastive_loss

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
def make_ssl_windows(X, window_size):

    windows = []

    for sentence in X:

        cur = create_windows(
            sentence,
            window_size,
            round(0.5*fs)
        )

        windows.append(cur)

    return np.concatenate(windows, axis=0)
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
def encode_sentence(segment, encoder, window_size, device):
    windows = create_windows(segment, window_size,window_size)  # non-overlapping

    X = torch.tensor(windows, dtype=torch.float32, device=device)

    with torch.no_grad():
        z = encoder.forward_sequence(X)

    h = z.reshape(-1, z.shape[-1])

    return h.cpu().numpy()
def encode_dataset(X, encoder, window_size, device):

    encoded = []

    for sentence in X:

        features = encode_sentence(
            sentence,
            encoder,
            window_size,
            device
        )

        encoded.append(features)

    return np.array(encoded)
def train_encoder(
    X,
    input_dim,
    latent_dim=64,
    hidden_dim=128,
    batch_size=128,
    epochs=50,
    lr=1e-3,
    device="cuda",
):
    model = Encoder(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        latent_dim=latent_dim
    ).to(device)

    vq = VectorQuantizer(n_embed=64, dim=latent_dim).to(device)

    ds = WindowDataset(X)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True)

    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(vq.parameters()),
        lr=lr
    )
    train_losses = []
    model.train()

    for epoch in range(epochs):
        losses = []
        cl_losses = []
        vq_losses = []
        code_usage = []
        # for x in dl:

        #     x = x.to(device)

        #     z, c = model.forward_sequence(x)

        #     ssl_loss = predictive_loss(
        #     z,
        #     c,
        #     model.prediction_heads,
        #     k_max=3
        #     )

        #     z_q, indices, vq_loss = vq(z)

        #     loss = ssl_loss + 0.05 * vq_loss
        for _, x1, x2 in dl:
            x1 = x1.to(device)
            x2 = x2.to(device)

            # =====================
            # SimCLR (OBJECTIVE)
            # =====================
            # z1, c2 = model.forward_sequence(x1)
            # z2, c2 = model.forward_sequence(x2)

            # loss_z = sequence_contrastive_loss(z1, z2)
            # loss_c = sequence_contrastive_loss(c1, c2)

        #     # cl_loss = loss_z + loss_c
            z1 = model.forward_sequence(x1)
            z2 = model.forward_sequence(x2)

            cl_loss = sequence_contrastive_loss(z1, z2,max_positions=16)
            # z, c = model.forward_sequence(x1)

        #     ssl_loss = predictive_loss(c, z, k=3)
        #     # =====================
        #     # VQ (AUXILIARY)
        #     # =====================
            z = torch.cat([z1, z2], dim=0)

            z_q, indices, vq_loss = vq(z)

            # =====================
            # TOTAL LOSS
            # =====================
            loss = cl_loss + 0.05 * vq_loss   # small weight!

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            losses.append(loss.item())
            cl_losses.append(cl_loss.item())
            vq_losses.append(vq_loss.item())
            code_usage.append(len(torch.unique(indices)))
        meanloss=np.mean(losses)
        train_losses.append(meanloss)

        print(
            f"Epoch {epoch+1:03d} | "
            f"total={np.mean(losses):.4f} "
            f"cl={np.mean(cl_losses):.4f} "
            f"vq={np.mean(vq_losses):.4f} "
            f"codes={np.mean(code_usage):.1f}"
        )

    model.eval()
    plt.figure(figsize=(6, 4))
    plt.plot(train_losses, label="Train loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training loss curve")
    plt.legend()
    plt.grid()
    plt.show()
  
    return model, vq


#parser = argparse.ArgumentParser()
#args = vars(parser.parse_args('--jitter_amt 1 --chan_noise .0 --weight_decay 1e-05 --LM_WEIGHT 4 --train_amt 1 --hidden_dim 500 --ks 4 --dropout 0.4 --num_layers 3 --eval_set 1 --decimation 6 --word_ct_weight 0.0 --clipamt .0001 --winstart -0.5 --normalization_strategy norm_times'.split()))
#wandb.init(project='pub_code')

####################load and prepare data##########################
# Load data
data_dir = "/Fridge/users/bala/sentence_decoding/data/HarvardSentences_Overt/"
lmspath="/Fridge/users/bala/sentence_decoding/"
X = np.loadtxt(os.path.join(data_dir, 'preprocessed/all_prepared_data.csv'),delimiter=',') # _miguel _long
speech_sensitive = False
if speech_sensitive:
    X = X.reshape((X.shape[0], -1, 68*2)) #could only store in 2D, re-shape to 3D here
else:
    X = X.reshape((X.shape[0], -1, 256)) #could only store in 2D, re-shape to 3D here

# X=normalize(X)
# X += 0.02 * np.random.randn(*X.shape)
#normalize
norm_strat = "typical"
if norm_strat == 'typical':
    X[:, :, :X.shape[-1]//2] = normalize(X[:, :, :X.shape[-1]//2])
    X[:, :, X.shape[-1]//2:] = normalize(X[:, :, X.shape[-1]//2:])
#Load sentences/labels
labels = pd.read_csv(os.path.join(data_dir, 'preprocessed/all_prepared_labels.csv')) 
# load tokens
with open(join(data_dir, "for_ctc/tokens.pkl"), "rb") as file:
    tokens = pickle.load(file)
# Final encoder for labels to go from tokens to labels.
enc_final = {v:k for k,v in enumerate(tokens)}


############################set up decoders##############################
# Set up a beam search decoder. Will take a second the first time. 
beam_search_decoder= ctc_decoder(
    lexicon = join(data_dir, 'for_ctc/lexicon_phrases.txt'), 
    tokens = join(data_dir, 'for_ctc/tokens_phrases.txt'),
    lm =join(lmspath, 'custom_lms/full_corpus_lm_3_abs_slm.binary'), #TODO: change, use a different LM later? 
    nbest=3,
    beam_size=100, #args['beam_width'],
    lm_weight=4, #TODO: in config
    word_score=-.26, #TODO: in config
    sil_token = '|', 
    unk_word = '<unk>',
)


# Get a greedy decoder ready as well,can be useful to see how much LM is helping.
greedy_decoder = GreedyCTCDecoder(tokens)
greedy = GreedyCTCDecoder(labels=list(enc_final.keys()))

######################### Get neural data/targets ready for training############################

# Prepare neural and target data for CTC loss
y_final = []
for t, targ in zip(labels['txt_label'], labels['ph_label']):
    targ = eval(targ)
    cur_y = []
    cur_y.append(enc_final['|'])
    for ph in targ:
        cur_y.append(enc_final[ph])
    cur_y.append(enc_final['|'])
    y_final.append(cur_y)

#Pad with -1
y_final_ = -1*np.ones((len(y_final), np.max([len(y) for y in y_final])))

# Store the lengths
targ_lengths =[]
for k, y in enumerate(y_final):
    y_final_[k, :len(y)] = np.array(y)
    targ_lengths.append(len(y))
targ_lengths = np.array(targ_lengths)
Y = y_final_


#shuffle labels (& lengths) to see whether it affects loss -> if you want to compare to chance performance
# idcs = np.arange(len(Y))
# np.random.shuffle(idcs)
# Y = Y[idcs]
# targ_lengths = targ_lengths[idcs]

lens = [round(l*33.33) for l in labels['length']] # Adjust lengths #TODO: in config args['sampling_rate'] 
# Finalize the lengths. 
outlens = targ_lengths
lens = np.array(lens)
lens = lens - 0 #TODO: in config args['samples_to_trim']
lens = [min(l, X.shape[1]) for l in lens]
# Adjust lenghts to be correct.
lens = np.array(lens)# Some lengths may be a sample over. 
gt_text = labels['txt_label'].values


# Set up the training, val, and test sets. 
print(X.shape, Y.shape)
trainsets = []
inds = np.arange(len(X))


np.random.seed(1337)

# data used for testing
test_inds = copy.deepcopy(inds[-90:]) #-len(inds)//20
np.random.shuffle(inds)

# Ignore these
off_limits = list(test_inds)
#off_limits = []

test_inds_eligible= inds
# Use 5% of the left-over data for val, 5% test, 90% to train.
# The final test data isn't touched yet. 
for k in range(10): 
    te_inds = test_inds_eligible[k*(len(inds)//20): (k+1)*(len(inds)//20)]
    te_inds = [i for i in te_inds if not i in off_limits] # for test set during training. 
    val_inds = test_inds_eligible[(k+2)*(len(inds)//20):(k+3)*(len(inds)//20)]
    val_inds = [i for i in val_inds if not i in te_inds and not i in off_limits]
    tr_inds = [i for i in inds if not i in list(te_inds) + list(val_inds)]    
    tr_inds = [i for i in tr_inds if not i in off_limits]
    trainsets.append((tr_inds, val_inds, te_inds))

# Get out the ground truth text. 
gt_text = labels['txt_label'].values
tokens

# Choose which fold to evaluate -> left this out, want all folds
# if not args['eval_set'] is None:  #TODO: config args['eval_set']
#     eval_set = args['eval_set']
#     trainsets = trainsets[eval_set:eval_set+1]

#set seed for torch
torch.manual_seed(129)
torch.cuda.manual_seed(129)

jitter = False #TODO: in config
if jitter: 
    # Now lets set up dataloaders and augmentations.
    #TODO: in config?
    b1args = {'winstart': 0, 'winend': 10,  'additive_noise_level': 0.0027354917297051813, 
            'scale_augment_low': 0.9551356218945801, 'scale_augment_high': 1.0713824626558794, 
            'blackout_len': 0.30682868940865543, 'blackout_prob': 0.04787032280216536,
            'random_channel_noise_sigma': 0.028305685438945617
            }
    #TODO: in config: args['jitter_amt'], args['decimation'], args['chan_noise']
    #TODO: check if decimation is right with my data
    train_jitter = Jitter((-0.5, 10.5), (b1args['winstart'], b1args['winend']), jitter_amt=1,sr=33.33, decimation=1)
    test_jitter = Jitter((-0.5,10.5), (b1args['winstart'], b1args['winend']), jitter_amt=0.0, sr=33.33,decimation=1)
    train_jitter.winsize, test_jitter.winsize

    lens[:] = train_jitter.winsize

    blackout = Blackout(b1args['blackout_len'], b1args['blackout_prob'])
    noise = AdditiveNoise(b1args['additive_noise_level'])
    chan_noise = LevelChannelNoise(.0)
    scale = ScaleAugment(b1args['scale_augment_low'], b1args['scale_augment_high'])

    composed = transforms.Compose([
        train_jitter,  blackout , noise, chan_noise, scale
    ])

    test_augs = transforms.Compose([
        test_jitter
    ])

# The word targets actually are not used (weight set to zero), but they are here in case you'd find them useful!
word_targets = []
for l in labels['txt_label'].values:
    word_targets.append(len(l.split(' ')))

n_wordtarg = np.max(word_targets)


# Split data into train/val/test sets. 
for train, val, test in trainsets:
    # Train test split, plus load into dataset
    # Limit data to be the same for the k oflds
    #val = val[:450]
    #test = test[:450]
    print('Sample sizes tr/val/test', len(train), len(val), len(test))
    train_amt = int(len(train)*1.0) #TODO: config args['train_amt']
    print('num samples', train_amt)
    #wandb.log({'num_samples':train_amt})
    train = train[:train_amt]
    lens = np.array(list(lens))

    word_targets = np.array(word_targets)

    X_tr, X_val, X_te = X[train], X[val], X[test]
    Y_tr, Y_val, Y_te = Y[train], Y[val], Y[test]
    print('Xtr', X_tr.shape, 'Y_tr', Y_tr.shape)
    lens_tr, lens_val, lens_te = lens[train], lens[val], lens[test]
    inds_tr, inds_val, inds_te = np.array(train), np.array(val), np.array(test) # for loading text labels.
    outlens_tr, outlens_val, outlens_te = outlens[train], outlens[val], outlens[test]
    word_targs_tr, word_targs_val, word_targs_te = word_targets[train], word_targets[val], word_targets[test]
    
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    fs = 33.33
    ssl_windows = make_ssl_windows(X_tr, round(1.5*fs))
    encoder,vq = train_encoder(
    ssl_windows,
    input_dim=X_tr.shape[-1],
    latent_dim=64,
    hidden_dim=128,
    epochs=50,
    device=device
    )
    
    Z_tr = encode_dataset(
    X_tr,
    encoder,
    round(1.5*fs),
    device=device
)
    Z_tr=normalize(Z_tr)
    print(Z_tr.shape)
    print(lens_tr[:10])
# X += 0.02 * np.random.randn(*X.shape)
#normalize
    Z_val = encode_dataset(
    X_val,
    encoder,
    round(1.5*fs),
    device=device
)
    Z_val=normalize(Z_val)
    Z_te = encode_dataset(
    X_te,
    encoder,
    round(1.5*fs),
    device=device
)
    Z_te=normalize(Z_te)
    train_dset = CTCDataset_Wordct(Z_tr, Y_tr, lens_tr, outlens_tr, inds_tr, word_targs_tr) #, transform=composed) #
    val_dset = CTCDataset_Wordct(Z_val, Y_val, lens_val, outlens_val, inds_val, word_targs_val) #, transform=test_augs) #
    test_dset = CTCDataset_Wordct(Z_te, Y_te, lens_te, outlens_te, inds_te, word_targs_te) #, transform=test_augs) #
    # TODO: Add transforms from torchaudio.transforms
    train_loader = DataLoader(train_dset, batch_size=64, shuffle=True)  #TODO: config args['bs']
    test_loader = DataLoader(test_dset, batch_size=min(X_te.shape[0], 64), shuffle=False) #TODO: config args['bs']
    val_loader = DataLoader(val_dset, batch_size=min(64, X_val.shape[0]), shuffle=False) 
    
    tdi = test_inds
    print(X.shape)
    X_final, Y_final, lens_final, outlens_final = X[tdi], Y[tdi], lens[tdi], outlens[tdi]
    Z_final = encode_dataset(
    X_final,
    encoder,
    round(2*fs),
    device=device
)
    Z_final=normalize(Z_final)
    inds_final = np.array(tdi)
    word_targs_final = word_targets[tdi]
    final_dset = CTCDataset_Wordct(Z_final, Y_final, lens_final, outlens_final, inds_final, word_targs_final) #,transform=test_augs) #
    
    break


# Now we load in the final realtime test blocks. 
final_loader = DataLoader(final_dset, batch_size=64, shuffle=False) ##TODO: config args['bs']
    
############################### Initialize the model########################
device = 'cuda'
if not False: #TODO: config args['feedforward']
    if not None is None: #TODO: args['pretrained'] 
        n_targ =  40 #TODO: config args['ndense']
    else: 
        n_targ=len((enc_final))


    if 'cnnrnn' == 'cnnrnn': #TODO: config args['model_type'], args['hidden_dim'], args['ks'], args['num_layers'], args['dropout']
        model = AUXCnnRnnClassifier(rnn_dim=500, KS= 4, 
                                         num_layers= 2,
                                         dropout=0.4, n_targ=n_targ,
                                  bidirectional=True, in_channels=Z_tr.shape[-1], nword_targ=n_wordtarg+1) 

#wandb.log({
#    'n_targ':len((enc_final)),
#    'in_channels':X_tr.shape[-1]
#})
print('n_targ',len(enc_final))
print('in_channels', Z_tr.shape[-1])

weight_decay = 1e-05 #TODO: config args['weight_decay']
if weight_decay is None:
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3) #TODO: config args['lr']
else: 
    optimizer = torch.optim.AdamW(model.parameters(), lr = 1e-3,  weight_decay=weight_decay) #TODO: config args['lr'] 1e-3

 #TODO: config args['lr'] 1e-3


# Optionally load a pre-trained model here.
load_model = False
if load_model:

    #don't load weights from first layer -> TODO: remove again?
    #checkpoint = torch.load("/Fridge/users/elena/Sentence_Decoding/results/T15/trained_model.pth", weights_only = True, map_location="cpu")
    model.load_state_dict(torch.load("/Fridge/users/elena/Sentence_Decoding/results_new_params/trained_model.pth", weights_only = True))
    #filtered_checkpoint = {k: v for k, v in checkpoint.items() if "preprocessing_conv" not in k}
    #model.load_state_dict(filtered_checkpoint, strict = False)
    model = model.to(device)
    # is quite helpful here and will lower the word error rate. 
    beam_search_decoder_final = ctc_decoder(
        lexicon = join(data_dir, 'for_ctc/lexicon_phrases.txt'), #_small
        tokens = join(data_dir, 'for_ctc/tokens_phrases.txt'), #_small
        lm =join(lmspath, 'custom_lms/full_corpus_lm_5_abs_slm.binary'),
        nbest=3,
        beam_size=3000,
        lm_weight=4.5,
        word_score=-.26,
        sil_token = '|', 
        unk_word = '<unk>')

    # Now we load in the final realtime test blocks. 
    # We need to set the batch size to be 1 to get wpms
    final_loader = DataLoader(final_dset, batch_size=1, shuffle=False)
    realtime_test_results = test_ensemble(model, final_loader, greedy, beam_search_decoder_final, gt_text, tokens, wandb_name = 'rt_', realtime_eval=True)
    wers = realtime_test_results[5]
    pers = realtime_test_results[6]
    print(np.mean(pers))
    print(np.mean(wers))
    train_loader2 = DataLoader(train_dset, batch_size=1, shuffle=False)
    res2 = test_ensemble(model,train_loader2, greedy, beam_search_decoder_final, gt_text, tokens, wandb_name = 'rt_', realtime_eval=True)
    wers2 = res2[5]
    print(np.mean(wers2))
    print(np.mean(wers2))


model = model.to(device)


#set up logging file
# Path to the file where stats will be logged
log_file = "/Fridge/users/bala/sentence_decoding/results_overt/training_test_log.csv"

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
torch.save(model.state_dict(), "/Fridge/users/bala/sentence_decoding/results_overt/trained_model.pth")
