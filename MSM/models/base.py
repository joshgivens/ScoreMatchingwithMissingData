import torch  # noqa: F401
from torch import nn


def fc_nn(indim: int, hidden_dim: list[int], outdim: int, activation=nn.ReLU(), final_bias=False) -> nn.Sequential:
    """A model to create a fully connected neural network with linear final layer.

    Args:
        indim (int): Number of input features
        hidden_dim (list[int]): List of hidden layer sizes
        outdim (int): Number of output features
        activation (Callable, optional): Activation layer type. Defaults to nn.ReLU().
        final_bias (bool, optional): Whether to include bias in final layer. Defaults to False.

    Returns:
        nn.Sequential: A Callable fully connected NN creator.
    """
    layers = []
    hidden_dim = [indim] + hidden_dim
    for i in range(len(hidden_dim)-1):
        layers.append(nn.Linear(hidden_dim[i], hidden_dim[i+1]))
        layers.append(activation)
    layers.append(nn.Linear(hidden_dim[-1], outdim, bias=final_bias))
    model = nn.Sequential(*layers)
    return model
