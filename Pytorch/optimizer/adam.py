import torch
import core.module as module
import core.parameter as parameter
import Algorithm.algorithm as algorithm




class Adam:
    def __init__(self, device, layer, beta1 = 0.9, beta2 = 0.999, eta = 3e-4, epsilon = 1e-7, weight_decay = 0.01, decay_eta = 1e-4, decay_part = [0]):
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.weight_decay = weight_decay

        self.eta = eta
        self.decay_eta = decay_eta
        self.b1 = 1.0
        self.b2 = 1.0

        self.V = []
        self.M = []
        self.p = layer

        for i in range(len(self.p)):
            self.V.append(torch.zeros_like(self.p[i].data, device=device))
            self.M.append(torch.zeros_like(self.p[i].data, device=device))

        self.is_decay_part = [False] * len(self.p)
        for dp in decay_part:
            self.is_decay_part[dp] = True


    def run(self, it):
        cur_eta = self.eta / (1.0 + self.decay_eta * it)
        self.b1 *= self.beta1
        self.b2 *= self.beta2

        b1 = 1.0 - self.b1
        b2 = 1.0 - self.b2
        a = cur_eta * (b2 ** 0.5) / b1
        b = self.epsilon * (b2 ** 0.5)
        decay_factor = 1.0 - cur_eta * self.weight_decay

        for i in range(len(self.p)):
            self.M[i].mul_(self.beta1).add_(self.p[i].grad, alpha = (1.0 - self.beta1))
            self.V[i].mul_(self.beta2).addcmul_(self.p[i].grad, self.p[i].grad, value = (1.0 - self.beta2))

            if self.is_decay_part[i]:
                self.p[i].data.mul_(decay_factor)

            denom = torch.sqrt(self.V[i]).add_(b)
            self.p[i].data.addcdiv_(self.M[i], denom, value = -a)




class Adams:
    def __init__(self, device, layers, beta1 = 0.9, beta2 = 0.999, eta = 3e-4, epsilon = 1e-7, weight_decay = 0.01, decay_eta = 1e-4):
        self.adams = []
        for i in range(len(layers)):
            self.adams.append(Adam(device, layers[i], beta1, beta2, eta, epsilon, weight_decay, decay_eta, [0]))

    def run(self, it):
        for adam in self.adams:
            adam.run(it)