import torch
import core.module as module
import core.parameter as parameter
import Algorithm.algorithm as algorithm

import layers.activations as activations
import layers.batch_norm as batch_norm
import layers.drop_out as drop_out
import layers.linear as linear
import layers.net as net
import layers.conv as conv
import layers.flatten as flatten
import layers.pool as pool

import optimizer.adam as adam
import optimizer.momentum as momentum

import Algorithm.tool_for_nn as tool
import MLPs.mlps as mlps
import display




class CNNs(module.BaseModule):
    def __init__(self, device, c_in, c_out):
        super().__init__()

        self.kernel_size = 3
        self.stride = 1
        self.padding = 1

        self.sequential = net.Sequential(
            layers = [
                conv.Conv(device, stride = 1, c_in = c_in, c_out = 32),
                batch_norm.Batch_Normalization(device, 32),
                activations.ReLu(alpha = 0.01),
                pool.Combined_Pooling(device),

                conv.Conv(device, stride = 1, c_in = 32, c_out = 64),
                batch_norm.Batch_Normalization(device, 64),
                activations.ReLu(alpha = 0.01),
                pool.Combined_Pooling(device),

                conv.Conv(device, stride = 1, c_in = 64, c_out = 128),
                batch_norm.Batch_Normalization(device, 128),
                activations.ReLu(alpha = 0.01),
                pool.Combined_Pooling(device),

                conv.Conv(device, stride = 1, c_in = 128, c_out = 256),
                batch_norm.Batch_Normalization(device, 256),
                activations.ReLu(alpha = 0.01),
                pool.Combined_Pooling(device),

                conv.Conv(device, stride = 1, c_in = 256, c_out = 256),
                batch_norm.Batch_Normalization(device, 256),
                activations.ReLu(alpha = 0.01),
                pool.Average_Pooling(),

                conv.Conv(device = device, kernel_size = 1, padding = 0, stride = 1, c_in = 256, c_out = 64),
                batch_norm.Batch_Normalization(device, 64),
                activations.ReLu(alpha = 0.01),
                flatten.Flatten()
            ]
        )

        # 36864 / 16
        self.nn_mlps = mlps.MLPs(device, 288*2, c_out)
        self.opti = adam.Adams(
            device = device,
            layers = self.sequential.parameters() + self.nn_mlps.sequential.parameters(),
            eta = 0.003, weight_decay = 0.01
        )

        # self.opti = momentum.Momentums(
        #     device = device,
        #     layers = self.sequential.parameters() + self.nn_mlps.sequential.parameters(),
        #     eta = 0.015
        # )
        self.step = 1


    def forward(self, inputs):
        A = self.sequential.forward(inputs)
        return self.nn_mlps.forward(A)


    def backward(self, y_true, y_pred):
        loss, grad_outputs = self.nn_mlps.sequential.get_loss(y_true, y_pred)
        grad_outputs = self.nn_mlps.sequential.backward(grad_outputs)
        return (loss, self.sequential.backward(grad_outputs))


    def fit(
        self, device, data, label, batch_size = 64, max_it = 100,
        patience = 10, delta = 1e-4,
        testing_stride = -1, test_data = None, test_label = None
    ):
        self.sequential.train()
        self.nn_mlps.train()

        N = data.shape[0]
        batch_size = min(N, batch_size)

        last_loss = 0.0
        patience_count = 0

        for it in range(1, max_it + 1):
            total_loss = 0.0
            sample = torch.randperm(N, device=device)

            for start in range(0, N, batch_size):
                end = min(N, start + batch_size)
                batch_index = sample[start : end]

                x = data[batch_index].to(device)
                y = label[batch_index].to(device)

                y_pred = self.forward(x)
                loss, grad_outputs = self.backward(y, y_pred)
                self.opti.run(self.step)

                total_loss += (loss.item() * (end - start))
                self.step += 1

            total_loss = total_loss / N
            if abs(total_loss - last_loss) < delta:
                patience_count += 1
                if patience_count >= patience:
                    return it
            else:
                patience_count = 0
            last_loss = total_loss

            if testing_stride != -1 and it % testing_stride == 0:
                pred = self.predict(device, test_data, is_need_original_y = True)
                display.show_accuracy_rate_and_number_iterations(device, pred[0], test_label, it)
                self.sequential.train()
                self.nn_mlps.train()

                loss = self.nn_mlps.sequential.get_loss(test_label, pred[1])[0]
                print(" -> TEST LOSS: " + str(loss.item()))
            else:
                print("IT #" + str(it) + ": " + "LOSS " + str(total_loss))
        return max_it


    def predict(self, device, inputs, batch_size = 64, threshold = 0.5, is_need_original_y = False):
        self.sequential.eval()
        self.nn_mlps.eval()

        list_y = []
        ori_y = []

        for start in range(0, inputs.shape[0], batch_size):
            end = min(inputs.shape[0], start + batch_size)
            x = inputs[start : end].to(device)

            pred = self.forward(x)
            if is_need_original_y:
                ori_y.append(pred)
            y = (pred >= threshold).float()
            list_y.append(y)

        if is_need_original_y:
            return torch.cat(list_y, dim = 0), torch.cat(ori_y, dim = 0)
        return torch.cat(list_y, dim = 0)