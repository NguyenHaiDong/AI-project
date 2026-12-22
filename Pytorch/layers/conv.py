import torch
import torch.nn.functional as F

import core.module as module
import core.parameter as parameter
import Algorithm.algorithm as algorithm
import layers.pad as pad
    



class Conv(module.BaseModule):
    def __init__(self, device, c_in, c_out, kernel_size = 3, stride = 1, padding = 1, dilation = 1):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

        self.c_in = c_in
        self.c_out = c_out
        self.h = 0
        self.w = 0

        self.W = parameter.Parameter(torch.randn(c_out, c_in * kernel_size * kernel_size, device = device) * algorithm.get_better_randn(c_in * kernel_size * kernel_size))
        self.B = parameter.Parameter(torch.zeros(c_out, 1, device = device))
        self.mem = None

        self.pad = pad.Mirror_Padding(self.padding)

    def parameters(self):
        return [self.W, self.B]


    def forward(self, inputs):
        N ,C, H, W = inputs.shape
        inputs = self.pad.forward(inputs)
        A_flatten = F.unfold(inputs, kernel_size = self.kernel_size, stride = self.stride, padding = 0, dilation = self.dilation)

        self.h = (H + 2 * self.padding - self.dilation * (self.kernel_size - 1) - 1) // self.stride + 1
        self.w = (W + 2 * self.padding - self.dilation * (self.kernel_size - 1) - 1) // self.stride + 1

        out = self.W.data @ A_flatten + self.B.data
        out = out.view(N, self.c_out, self.h, self.w)

        if self.training:
            self.mem = inputs
        return out


    def backward(self, grad_outputs):
        N ,C, H, W = grad_outputs.shape
        E_flatten = grad_outputs.reshape(N, self.c_out, -1)
        A_flatten = F.unfold(self.mem, kernel_size = self.kernel_size, stride = self.stride, padding = 0, dilation = self.dilation)

        self.W.grad = torch.bmm(E_flatten, A_flatten.transpose(1, 2)).sum(dim=0)
        self.B.grad = torch.sum(grad_outputs, dim=(0, 2, 3)).unsqueeze(1)

        E_unfold = self.W.data.T @ E_flatten
        grad_outputs = F.fold(
            E_unfold,
            output_size = (self.mem.shape[2], self.mem.shape[3]),
            kernel_size = self.kernel_size,
            stride = self.stride,
            padding = 0,
            dilation = self.dilation
        )
        grad_outputs = self.pad.backward(grad_outputs)
        return grad_outputs