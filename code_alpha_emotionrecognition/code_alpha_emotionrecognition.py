import librosa
import numpy as np

def extract_features(file_path):
    # Load audio
    audio, sample_rate = librosa.load(file_path, res_type='kaiser_fast', duration=3, offset=0.5)
    
    # Extract MFCCs
    mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
    
    # Pad or truncate to ensure uniform input length
    pad_width = 150 - mfccs.shape[1]
    mfccs = np.pad(mfccs, pad_width=((0,0), (0, pad_width)), mode='constant')
    
    return mfccs

# Example Model Structure (PyTorch-like)
import torch.nn as nn

class SERModel(nn.Module):
    def __init__(self):
        super(SERModel, self).__init__()
        # CNN layer for spatial features
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        # LSTM for temporal dependencies
        self.lstm = nn.LSTM(input_size=..., hidden_size=128, batch_first=True)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        # ... logic to pass through conv then lstm ...
        return output