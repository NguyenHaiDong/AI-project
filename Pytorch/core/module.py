import torch
import Algorithm.algorithm as algorithm
import core.parameter as paramater




class BaseModule:
    def __init__(self):
        self.training = True
        self.cache = {}

    def forward(self, inputs):
        raise NotImplementedError

    def backward(self, grad_outputs):
        raise NotImplementedError

    def parameters(self):
        return []

    def train(self):
        self.training = True

    def eval(self):
        self.training = False