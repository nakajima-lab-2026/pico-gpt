import numpy as np

from pico_gpt.tensor import Tensor


def softmax(x: Tensor, axis: int = -1) -> Tensor:
    # safe-softmax. 詳しくはノートブックで
    m = np.max(
        x.data,
        axis=axis,
        keepdims=True,
    )
    shifted = x - m
    exp = shifted.exp()
    return exp / exp.sum(axis=axis, keepdims=True)


def relu(x: Tensor) -> Tensor:
    return x.relu()


def cross_entropy(
    logits: Tensor,
    targets: np.ndarray,
) -> Tensor:
    vocab_size = logits.shape[-1]

    logits = logits.reshape(-1, vocab_size)
    targets = targets.reshape(-1)

    # logsumexp trick. 詳しくはノートブックで
    m = np.max(
        logits.data,
        axis=-1,
        keepdims=True,
    )

    shifted = logits - m

    logsumexp = shifted.exp().sum(axis=-1).log() + m.reshape(-1)

    rows = np.arange(logits.shape[0])
    correct_logits = logits[rows, targets]

    return (logsumexp - correct_logits).mean()
