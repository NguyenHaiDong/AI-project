import torch
import core.module as module
import core.parameter as parameter
import Algorithm.algorithm as algorithm

import layers.activations as activations
import layers.batch_norm as batch_norm
import layers.drop_out as drop_out
import layers.linear as linear
import layers.net as net

import optimizer.adam as adam
import Algorithm.tool_for_nn as tool




class MLPs(module.BaseModule):
    def __init__(self, device, c_in, c_out):
        super().__init__()

        self.sequential = net.Sequential(
            layers = [
                linear.Linear(device, c_in, 256),
                batch_norm.Batch_Normalization(device = device, c_in = 256, dim = (0)),
                activations.ReLu(alpha = 0.01),
                drop_out.Drop_out(drop_out = 0.1),

                linear.Linear(device, 256, 128),
                batch_norm.Batch_Normalization(device = device, c_in = 128, dim = (0)),
                activations.ReLu(alpha = 0.01),
                drop_out.Drop_out(drop_out = 0.2),

                linear.Linear(device, 128, c_out),
                activations.Sigmoid()
            ]
        )

        self.opti = adam.Adams(
            device = device,
            layers = self.sequential.parameters(),
            eta = 0.003,
        )
        self.fit_manager = tool.Fit_Manager(device)


    def forward(self, inputs):
        return self.sequential.forward(inputs)

    def backward(self, y_true, y_pred):
        loss, grad_outputs = self.sequential.layers[-1].get_loss(y_true, y_pred)
        return (loss, self.sequential.backward(grad_outputs))

    def gradient_descent(self, it):
        self.opti.run(it)

    def train(self):
        self.training = True
        self.sequential.train()

    def eval(self):
        self.training = False
        self.sequential.eval()


    def fit(
        self, device, data, label, batch_size = 64, delta = 1e-4, max_it = 100, 
    ):
        self.sequential.train()
        N = data.shape[0]
        batch_size = min(N, batch_size)

        for it in range(1, max_it + 1):
            sample = torch.randperm(N, device=device)

            for start in range(0, N, batch_size):
                end = min(N, start + batch_size)
                batch_index = sample[start : end]

                x = data[batch_index].to(device)
                y = label[batch_index].to(device)

                y_pred = self.forward(x)
                loss, grad_outputs = self.backward(y, y_pred)
                self.opti.run(it)

                if loss < delta:
                    return it
        return max_it


    def predict(self, inputs, threshold = 0.5):
        self.sequential.eval()
        out = self.sequential.forward(inputs)
        return (out >= threshold).float()
