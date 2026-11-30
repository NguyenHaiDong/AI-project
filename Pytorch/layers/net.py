import torch
import core.module as module
import core.parameter as parameter
import Algorithm.algorithm as algorithm




class Sequential(module.BaseModule):
    def __init__(self, layers):
        super().__init__()
        self.layers = layers


    def train(self):
        for i in range(len(self.layers)):
            self.layers[i].train()


    def eval(self):
        for i in range(len(self.layers)):
            self.layers[i].eval()


    def forward(self, inputs):
        for i in range(len(self.layers)):
            inputs = self.layers[i].forward(inputs)
        return inputs


    def backward(self, outputs_grad):
        for i in range(len(self.layers) - 1, -1, -1):
            outputs_grad = self.layers[i].backward(outputs_grad)
        return outputs_grad


    def parameters(self):
        para = []
        for layer in self.layers:
            temp = layer.parameters()
            if len(temp) == 0:
                continue
            para.append(temp)
        return para


    def get_loss(self, y_true, y_pred):
        return self.layers[-1].get_loss(y_true, y_pred)