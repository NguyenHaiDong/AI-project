import torch
import core.module as module
import core.parameter as parameter
import Algorithm.algorithm as algorithm




class Linear(module.BaseModule):
    def __init__(self, device, c_in = 64, c_out = 64):
        super().__init__()
        self.W = parameter.Parameter(torch.randn(c_in, c_out, device=device) * algorithm.get_better_randn(c_in))
        self.B = parameter.Parameter(torch.zeros(1, c_out, device=device))

    def parameters(self):
            return [self.W, self.B]
    
    def zero_grad(self):
        self.W.zero_grad()
        self.B.zero_grad()


    def forward(self, inputs):
        if self.training == True:
            self.cache["inputs"] = inputs
        return inputs @ self.W.data + self.B.data


    def backward(self, grad_outputs):
        inputs = self.cache["inputs"]
        self.W.grad = inputs.T @ grad_outputs
        self.B.grad = torch.sum(grad_outputs, dim = 0, keepdim = True)

        self.cache["Z"] = grad_outputs @ self.W.data.T
        return self.cache["Z"]