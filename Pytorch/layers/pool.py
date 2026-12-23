import torch
import torch.nn.functional as F
import core.module as module
import core.parameter as parameter




class Max_Pooling(module.BaseModule):
    def __init__(self, kernel_size = 2, stride = 2, padding = 0, dilation = 1):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.cache = None


    def forward(self, A):
        N, C, H, W = A.shape
        H_out = (H + 2 * self.padding - self.dilation * (self.kernel_size - 1) - 1) // self.stride + 1
        W_out = (W + 2 * self.padding - self.dilation * (self.kernel_size - 1) - 1) // self.stride + 1

        A_unfold = F.unfold(A, kernel_size = self.kernel_size, stride = self.stride, padding = self.padding, dilation = self.dilation)
        A_unfold = A_unfold.reshape(N, C, self.kernel_size * self.kernel_size, H_out * W_out)

        values, indices = torch.max(A_unfold, dim = 2)

        A_unfold = values
        A_unfold = A_unfold.reshape(N, C, H_out, W_out)

        if self.training:
            self.cache = [indices, A.shape]
        return A_unfold


    def backward(self, dout):
        indices, shape = self.cache
        N, C, H, W = shape

        A_flat = dout.reshape(N, C, 1, -1)

        A_unfold = torch.zeros(N, C, self.kernel_size * self.kernel_size, A_flat.shape[-1], dtype = dout.dtype, device = dout.device)
        A_unfold.scatter_(dim = 2, index = indices.unsqueeze(2), src = A_flat)
        A_unfold = A_unfold.reshape(N, C * self.kernel_size * self.kernel_size, A_unfold.shape[-1])

        return F.fold(A_unfold, output_size = (H, W), kernel_size = self.kernel_size, stride = self.stride, padding = self.padding, dilation = self.dilation)




class Average_Pooling(module.BaseModule):
    def __init__(self, kernel_size = 2, stride = 2, padding = 0, dilation = 1):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.cache = None


    def forward(self, A):
        N, C, H, W = A.shape
        H_out = (H + 2 * self.padding - self.dilation * (self.kernel_size - 1) - 1) // self.stride + 1
        W_out = (W + 2 * self.padding - self.dilation * (self.kernel_size - 1) - 1) // self.stride + 1

        A_unfold = F.unfold(A, kernel_size = self.kernel_size, stride = self.stride, padding = self.padding, dilation = self.dilation)
        A_unfold = A_unfold.view(N, C, self.kernel_size * self.kernel_size, H_out * W_out)

        values = torch.mean(A_unfold, dim = 2)

        A_unfold = values
        A_unfold = A_unfold.view(N, C, H_out, W_out)

        if self.training:
            self.cache = A.shape
        return A_unfold


    def backward(self, dout):
        shape = self.cache
        N, C, H, W = shape
        sz = self.kernel_size * self.kernel_size

        A_flat = dout.reshape(N, C, 1, -1)
        A_unfold = (A_flat / sz).expand(-1, -1, sz, -1).reshape(N, C * sz, -1)

        return F.fold(A_unfold, output_size = (H, W), kernel_size = self.kernel_size, stride = self.stride, padding = self.padding, dilation = self.dilation)




class Combined_Pooling(module.BaseModule):
    def __init__(self, device, kernel_size = 2, stride = 2, padding = 0, dilation = 1, beta1 = 0.95, beta2 = 0.05):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.cache = None

        self.beta1 = parameter.Parameter(torch.tensor([beta1], device = device))
        self.beta2 = parameter.Parameter(torch.tensor([beta2], device = device))


    def parameters(self):
        return [self.beta1, self.beta2]


    def forward(self, A):
        N, C, H, W = A.shape
        H_out = (H + 2 * self.padding - self.dilation * (self.kernel_size - 1) - 1) // self.stride + 1
        W_out = (W + 2 * self.padding - self.dilation * (self.kernel_size - 1) - 1) // self.stride + 1

        A_unfold = F.unfold(A, kernel_size = self.kernel_size, stride = self.stride, padding = self.padding, dilation = self.dilation)
        A_unfold = A_unfold.reshape(N, C, self.kernel_size * self.kernel_size, H_out * W_out)

        maxs, indices = torch.max(A_unfold, dim = 2, keepdim = True)
        means = torch.mean(A_unfold, dim = 2, keepdim = True)

        A_unfold = maxs * self.beta1.data + means * self.beta2.data
        A_unfold = A_unfold.reshape(N, C, H_out, W_out)

        if self.training:
            self.cache = [maxs, means, indices, A.shape]
        return A_unfold


    def backward(self, dout):
        maxs, means, indices, shape = self.cache
        N, C, H, W = shape
        sz = self.kernel_size * self.kernel_size

        A_flat = dout.reshape(N, C, 1, -1)
        self.beta1.grad = (A_flat * maxs).sum()
        self.beta2.grad = (A_flat * means).sum()

        grad_max = A_flat * self.beta1.data
        grad_mean = A_flat * (self.beta2.data / sz)

        A_unfold = grad_mean.expand(-1, -1, sz, -1).clone()
        A_unfold.scatter_add_(dim = 2, index = indices, src = grad_max)

        A_unfold = A_unfold.reshape(N, C * self.kernel_size * self.kernel_size, A_unfold.shape[-1])
        return F.fold(A_unfold, output_size = (H, W), kernel_size = self.kernel_size, stride = self.stride, padding = self.padding, dilation = self.dilation)