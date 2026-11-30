import torch
import core.module as module
import core.parameter as parameter
import Algorithm.algorithm as algorithm




class ReLu(module.BaseModule):
    def __init__(self, alpha = 0.01):
        super().__init__()
        self.alpha = alpha
        self.mask = None

    def forward(self, inputs):
        self.mask = inputs > 0
        return torch.where(self.mask, inputs, inputs * self.alpha)

    def backward(self, grad_outputs):
        return torch.where(self.mask, grad_outputs, grad_outputs * self.alpha)




class Sigmoid(module.BaseModule):
    def __init__(self, left_clamp = -88.0, right_clamp = 88.0):
        super().__init__()
        self.left_clamp = left_clamp
        self.right_clamp = right_clamp
        self.output = None

    def forward(self, inputs):
        inputs_clamped = torch.clamp(inputs, min = self.left_clamp, max = self.right_clamp)
        if self.training:
            self.output = 1.0 / (1.0 + torch.exp(-inputs_clamped))
            return self.output
        else:
            return 1.0 / (1.0 + torch.exp(-inputs_clamped))

    def backward(self, grad_outputs):
        return grad_outputs * self.output * (1.0 - self.output)

    def get_loss(self, y_true, y_pred, eps=1e-7):
        y_pred_clamped = torch.clamp(y_pred, min=eps, max=1.0 - eps)
        loss = -(y_true * torch.log(y_pred_clamped) + (1.0 - y_true) * torch.log(1.0 - y_pred_clamped))
        grad = (y_pred_clamped - y_true) / (y_pred_clamped * (1.0 - y_pred_clamped) * y_pred.numel())
        return loss.mean(), grad