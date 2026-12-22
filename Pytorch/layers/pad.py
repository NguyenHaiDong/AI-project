import torch
import core.module as module




def check(A, padding):
        N, C, H, W = A.shape
        if padding >= H or padding >= W:
            raise ValueError(
                f"[!] MIRROR PADDING: padding ({padding}) must be smaller than image size ({H}x{W})!"
            )


class Mirror_Padding(module.BaseModule):
    def __init__(self, padding):
        super().__init__()
        if padding < 0:
            raise ValueError(f"[!] MIRROR PADDING : padding must not be negative !")
        self.padding = padding


    def forward(self, A):
        check(A, self.padding)
        if self.padding == 0:
            return A

        left_padding = A[:, :, :, 1 : (1 + self.padding)]
        right_padding = A[:, :, :, (-1 - self.padding) : -1]

        left_padding = torch.flip(left_padding, dims = [3])
        right_padding = torch.flip(right_padding, dims = [3])
        A = torch.cat([left_padding, A, right_padding], dim = 3)

        top_padding = A[:, :, 1 : (1 + self.padding), :]
        bottom_padding = A[:, :, (-1 - self.padding) : -1, :]

        top_padding = torch.flip(top_padding, dims = [2])
        bottom_padding = torch.flip(bottom_padding, dims = [2])
        A = torch.cat([top_padding, A, bottom_padding], dim = 2)
        return A


    def backward(self, grad_outputs):
        if self.padding == 0:
            return grad_outputs

        out1 = grad_outputs[:, :, self.padding : -self.padding, :].clone()
        top_padding = grad_outputs[:, :, :self.padding, :]
        bottom_padding = grad_outputs[:, :, -self.padding:, :]

        top_padding = torch.flip(top_padding, dims = [2])
        bottom_padding = torch.flip(bottom_padding, dims = [2])
        out1[:, :, 1 : self.padding + 1, :] += top_padding
        out1[:, :, -self.padding - 1 : -1, :] += bottom_padding
        
        out2 = out1[:, :, :, self.padding : -self.padding].clone()
        left_padding = out1[:, :, :, :self.padding]
        right_padding = out1[:, :, :, -self.padding:]

        left_padding = torch.flip(left_padding, dims = [3])
        right_padding = torch.flip(right_padding, dims = [3])
        out2[:, :, :, 1 : self.padding + 1] += left_padding
        out2[:, :, :, -self.padding - 1 : -1] += right_padding
        return out2




class Zero_Padding(module.BaseModule):
    def __init__(self, padding):
        super().__init__()
        if padding < 0:
            raise ValueError(f"[!] MIRROR PADDING : padding must not be negative !")
        self.padding = padding


    def forward(self, A):
        if self.padding == 0:
            return A

        col_padding = torch.zeros((A.shape[0], A.shape[1], A.shape[2], self.padding) , device = A.device)
        A = torch.cat([col_padding, A, col_padding], dim = 3)

        row_padding = torch.zeros((A.shape[0], A.shape[1], self.padding, A.shape[3]) , device = A.device)
        A = torch.cat([row_padding, A, row_padding], dim = 2)
        return A


    def backward(self, grad_outputs):
        if self.padding == 0:
            return grad_outputs
        return grad_outputs[:, :, self.padding:-self.padding, self.padding:-self.padding].contiguous()