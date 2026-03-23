from abc import abstractmethod
from functools import wraps

from ..datasets import Dataset
from ..decorating_metaclass import ApplyDecorator

class NotFittedError(ValueError, AttributeError):
    """Error to be raised if 'predict' or 'transform' is called before 'fit'."""

def addmetadata(func):
    @wraps(func)
    def wrapper(self, *args, **kwargs):
        new_dataset = func(self, *args, **kwargs)
        if isinstance(new_dataset, Dataset):
            new_dataset.metadata = new_dataset.metadata.copy()
            new_dataset.metadata.update({
                'transformer': '{}.{}'.format(type(self).__name__, func.__name__),
                'params': self._params,
                'previous': [a for a in args if isinstance(a, Dataset)]
            })
        return new_dataset
    return wrapper


BaseClass = ApplyDecorator(addmetadata)

class Transformer(BaseClass):
    @abstractmethod
    def __init__(self, **kwargs):
        self._params = kwargs

    def fit(self, dataset):
        return self

    def predict(self, dataset):
        raise NotImplementedError("'predict' is not supported for this class. "
            "Perhaps you meant 'transform' or 'fit_predict' instead?")

    def transform(self, dataset):
        raise NotImplementedError("'transform' is not supported for this class."
            " Perhaps you meant 'predict' or 'fit_transform' instead?")

    def fit_predict(self, dataset):
        return self.fit(dataset).predict(dataset)

    def fit_transform(self, dataset):
        return self.fit(dataset).transform(dataset)
