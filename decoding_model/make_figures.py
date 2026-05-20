import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt

log_file = "/Fridge/users/bala/sentence_decoding/results_original_decoder_w_mimed/training_test_log.csv"

data = pd.read_csv(log_file)
training_loss = np.array(data["tr_loss"])
test_loss = np.array(data["te_loss"]) #data['te_loss'].apply(lambda x: float(eval("torch." + x).item())).to_numpy() #convert from string-representation of tensor to numpy
wer = np.array(data['wer'])
cer = np.array(data['cer'])
per = np.array(data['per'])
epochs = np.array(data['epoch'])

print("WER: " + str(np.sum(wer[-5::])/5*100))
print("CER: " + str(np.sum(cer[-5::])/5*100))
print("PER: " + str(np.sum(per[-5::])/5*100))



#figure for PER, WER and CER
plt.figure()
plt.plot(epochs, wer, label='WER', color='green', linestyle='--', marker='s')
plt.plot(epochs, cer, label='CER', color='red', linestyle='-', marker='d')
plt.plot(epochs, per, label='PER', color='blue', linestyle='-', marker='d')
plt.title('WER, PER and CER Over Epochs', fontsize=16)
plt.xlabel('Epochs', fontsize=12)
plt.ylabel('Error Rate', fontsize=12)

plt.grid(True, linestyle='--', alpha=0.6)
plt.legend(fontsize=12)
plt.savefig("/Fridge/users/bala/sentence_decoding/results_original_decoder_w_mimed/results_errors_new_noise.png")
plt.show()




####figure with subplots
# Create the figure and subplots
fig, axes = plt.subplots(2, 1, figsize=(10, 10))  # 2 rows, 1 column

# First subplot: Losses
axes[0].plot(epochs, test_loss, label='Test Loss', color='blue', linestyle='--', marker='o')
axes[0].plot(epochs, training_loss, label='Training Loss', color='orange', linestyle='-', marker='x')

axes[0].set_title('Training and Test Loss Over Epochs', fontsize=16)
axes[0].set_xlabel('Epochs', fontsize=12)
axes[0].set_ylabel('Loss', fontsize=12)
axes[0].grid(True, linestyle='--', alpha=0.6)
axes[0].legend(fontsize=12)

# Second subplot: WER and CER
axes[1].plot(epochs, wer, label='WER', color='green', linestyle='--', marker='s')
axes[1].plot(epochs, cer, label='CER', color='red', linestyle='-', marker='d')
axes[1].plot(epochs, per, label='PER', color='blue', linestyle='-', marker='d')
axes[1].set_title('WER and CER Over Epochs', fontsize=16)
axes[1].set_xlabel('Epochs', fontsize=12)
axes[1].set_ylabel('Error Rate', fontsize=12)
axes[1].set_ylim([0,1.1])
axes[1].grid(True, linestyle='--', alpha=0.6)
axes[1].legend(fontsize=12)

# Adjust layout for better spacing
plt.tight_layout()
# plt.show()
# save the plot
plt.savefig("/Fridge/users/bala/sentence_decoding/results_original_decoder_w_mimed/results_new_noise.png")