import torch
import core.module as module
import core.parameter as parameter
import Algorithm.algorithm as algorithm




class Momentum:
    def __init__(self, device, layer, eta = 0.01, gamma = 0.9, decay_rate = 1e-3, weight_decay = 0.01, decay_part = [0]):
        self.eta = eta
        self.gamma = gamma
        self.decay_rate = decay_rate
        self.weight_decay = weight_decay

        self.V = []
        self.p = layer
        for i in range(len(self.p)):
            self.V.append(torch.zeros_like(self.p[i].data, device=device))

        self.is_decay_part = [False] * len(self.p)
        for dp in decay_part:
            self.is_decay_part[dp] = True


    def run(self, it):
        cur_eta = self.eta / (1.0 + self.decay_rate * it)
        decay_factor = 1.0 - cur_eta * self.weight_decay
        eta_gamma = cur_eta * self.gamma

        for i in range(len(self.p)):
            self.V[i].mul_(self.gamma).add_(self.p[i].grad)
            if self.is_decay_part[i] == True:
                self.p[i].data.mul_(decay_factor)
            self.p[i].data.add_(self.p[i].grad, alpha = -cur_eta).add_(self.V[i], alpha = -eta_gamma)




class Momentums:
    def __init__(self, device, layers, eta = 0.01, gamma = 0.9, decay_rate = 1e-3, weight_decay = 0.01, decay_part = [[0]]):
        self.momens = []
        for i in range(len(layers)):
            self.momens.append(Momentum(device, layers[i], eta, gamma, decay_rate, weight_decay, decay_part[i]))

    def run(self, it):
        for momen in self.momens:
            momen.run(it)