from torch.utils.data import Subset


class SubsetPassthrough(Subset):
    def __getattr__(self, item):
        if hasattr(self.dataset, item):
            return getattr(self.dataset, item)
        raise AttributeError