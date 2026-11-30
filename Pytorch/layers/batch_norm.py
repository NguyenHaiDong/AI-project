import torch
import core.module as module
import core.parameter as parameter
import Algorithm.algorithm as algorithm




class Batch_Normalization(module.BaseModule):
    def __init__(self, device, c_in, epsilon = 1e-5, momentum = 0.2, eta = 0.01, dim = (0, 2, 3), var_run = 1.0, mu_run = 0.0):
        super().__init__()
        self.dim = (dim,) if isinstance(dim, int) else dim
        shape = [1] * (len(self.dim) + 1)
        shape[1] = c_in

        self.epsilon = epsilon
        self.momentum = momentum
        self.eta = eta

        self.mu_run = mu_run.to(device) if isinstance(mu_run, torch.Tensor) else torch.full(shape, float(mu_run), device = device)
        self.var_run = var_run.to(device) if isinstance(var_run, torch.Tensor) else torch.full(shape, float(var_run), device = device)
        self.inv_var_run = torch.sqrt(self.var_run + self.epsilon)
        self.inv_var = 1.0
        self.Z_hat = None

        self.gamma = parameter.Parameter(torch.ones(shape, device = device))
        self.beta = parameter.Parameter(torch.zeros(shape, device = device))

    def parameters(self):
        return [self.gamma, self.beta]


    def forward(self, Z):
        m = 1
        for d in self.dim:
            m *= Z.shape[d]

        if self.training:
            mu = torch.sum(Z, dim = self.dim, keepdim = True) / m
            var = torch.var(Z, dim = self.dim, keepdim = True, unbiased=False)
            self.inv_var = torch.sqrt(var + self.epsilon)

            self.Z_hat = (Z - mu) / self.inv_var
            Z_out = self.Z_hat * self.gamma.data + self.beta.data

            self.mu_run = self.mu_run * (1 - self.momentum) + mu.detach() * self.momentum
            self.var_run = self.var_run * (1 - self.momentum) + var.detach() * self.momentum
            self.inv_var_run = torch.sqrt(self.var_run + self.epsilon)
        else:
            self.Z_hat = (Z - self.mu_run) / self.inv_var_run
            Z_out = self.Z_hat * self.gamma.data + self.beta.data
        return Z_out


    def backward(self, Z_hat_grad):
        m = 1
        for d in self.dim:
            m *= Z_hat_grad.shape[d]

        self.beta.grad = torch.sum(Z_hat_grad, dim=self.dim, keepdim=True)
        self.gamma.grad = torch.sum(Z_hat_grad * self.Z_hat, dim=self.dim, keepdim=True)

        Z_grad = (self.gamma.data / self.inv_var) * (
            Z_hat_grad - (self.beta.grad / m) - self.Z_hat * (self.gamma.grad / m)
        )

        self.gamma.data -= self.eta * self.gamma.grad
        self.beta.data -= self.eta * self.beta.grad
        return Z_grad