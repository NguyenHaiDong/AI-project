class Parameter:
    def __init__(self, tensor):
        self.data = tensor
        self.grad = None

    def zero_grad(self):
        self.grad = None