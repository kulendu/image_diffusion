import torch

def train(model, optimizer, dataloader, epochs=20):
    model.train() # initialize the training

    for epoch in epochs:
        total_loss = 0
        for x_0, _ in dataloader:
            pass