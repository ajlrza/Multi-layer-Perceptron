import torch

import numpy as np
import torch.optim as opt 

import torch.nn as nn  
import torch.nn.functional as f 

from torch.utils.data import DataLoader, Dataset  

# --------------------------------------------------------------------

# WIP

class MLP(nn.Module):
    def __init__(self, prec: type, in_feat: int, out_feat: int) -> None:
        super().__init__()

        self.prec = prec
        self.layers = nn.Sequential(
            nn.Linear(in_feat, out_feat),
            nn.ReLU(),
            nn.Linear(out_feat, in_feat),
            nn.ReLU(),
            nn.Linear(in_feat, out_feat),
            nn.ReLU(),
            nn.Linear(out_feat, in_feat)
        )

    def train(self, x_train, y_train, epoch_num: int):
        self.optim = opt.Optimizer(x_train, defaults={})

        for i in range(epoch_num):

            forward = self.layers.forward(x_train)
            print(forward)

            loss = nn.BCELoss()(forward, y_train)
            self.optim.zero_grad()

            backward = torch.autograd.backward(loss)
            grads = torch.autograd.grad(outputs=loss, inputs=forward, allow_unused=True)

            self.optim.step()
            print(f"Training loss: {loss}")
