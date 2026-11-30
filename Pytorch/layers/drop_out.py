import torch
import core.module as module
import core.parameter as parameter
import Algorithm.algorithm as algorithm




class Drop_out(module.BaseModule):
    def __init__(self, drop_out):
        super().__init__()
        self.drop_out = drop_out
        self.scale = 1.0 / (1.0 - self.drop_out)
        self.mask = None


    def forward(self, inputs):
        if self.training == False:
            return inputs
        self.mask = (torch.rand_like(inputs) > self.drop_out).float() * self.scale
        return inputs * self.mask


    def backward(self, grad_outputs):
        return grad_outputs * self.mask