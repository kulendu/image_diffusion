import torch
from dataclasses import dataclass, field
import torch.nn as nn
import torch.optim as optim 

device = "mps" if torch.backends.mps.is_available() else "cpu"

print(f"Device detected: {device}")

'''
Training a NN for Diffusion Model is just optimizing the noise accurately to denoise the data.
Goal: Minimize the difference between actual loss and predicted loss.

The network has two fully connected layers with a ReLU activation function in between.
'''
class DenoisingNN(nn.Module):
    def __init__(self, input_dim=28*28, hidden_dim=128, output_dim=28*28):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

        print(f"Model running on: {device}")

    # function for computing the defined model from IO to OP
    def forward(self, x):
        return self.fc(x)
    
    '''
    Adding noise for simulating the transformation of original data
    to noisy data.
    Params:
    original data, time step, and noise parameter as inputs 
    and returns the noisy data and the noise added.

    x_0: original data
    t: time step
    alpha_t: noise parameter
    epsilon: noise
    x_t: noisy data
    model: trained model
    '''
    def forward_process(x_0, t, alpha_t): 
        epsilon = torch.randn_like(x_0) # epsilon is noise here
        alpha_t = torch.tensor(alpha_t)
        x_t = torch.sqrt(alpha_t) * x_0 + torch.sqrt(1 - alpha_t) * epsilon
        return x_t, epsilon
    
    # denoising: but here the reconstruction to original data from the noise is done using NN
    def reverse_process(x_t, model, t, alpha_t):
        x_t_reconstructed = model(x_t)
        return x_t_reconstructed



if __name__ == "__main__":
    DenoisingNN()