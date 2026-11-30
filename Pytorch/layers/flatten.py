import torch
import torch.nn.functional as F

import core.module as module
import core.parameter as parameter
import Algorithm.algorithm as algorithm




class Flatten(module.BaseModule):
    def __init__(self):
        super().__init__()
        self.cache = None

    def forward(self, inputs):
        N = inputs.shape[0]
        if self.training:
            self.cache = inputs.shape
        return inputs.view(N, -1)

    def backward(self, grad_outputs):
        N, C, H, W = self.cache
        return grad_outputs.view(N, C, H, W)




class GAP(module.BaseModule):
    def __init__(self):
        super().__init__()
        self.cache = None

    def forward(self, inputs):
        if self.training:
            self.cache = inputs.shape
        return inputs.mean(dim=(2, 3))

    def backward(self, grad_outputs):
        N, C, H, W = self.cache
        return grad_outputs.view(N, C, 1, 1).expand(N, C, H, W) / (H * W)