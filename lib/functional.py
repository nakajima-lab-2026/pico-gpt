import numpy as np

from lib.tensor import Tensor


def softmax(x: Tensor, axis: int = -1) -> Tensor:
    # x_iが大きければexp(x_i)でオーバーフローする可能性があるので、最大値を引いてからexpする
    m = np.max(
        x.data,
        axis=axis,
        keepdims=True,
    )
    shifted = x - Tensor(m)  # 全て0以下
    exp = shifted.exp()  # 全て[0, 1]の範囲
    # exp(m)が分母分子相殺するからこれでいい
    return exp / exp.sum(axis=axis, keepdims=True)


def relu(x: Tensor) -> Tensor:
    return x.relu()


def cross_entropy(
    logits: Tensor,
    targets: np.ndarray,
) -> Tensor:
    """正解IDの平均NLL（公開教材3.1）。最後の軸を語彙Kとして全ての文・位置で平均する。

    -log softmax(logits)[target] = logsumexp(logits) - logits[target]。
    固定データでは平均NLLの最小化と尤度の最大化は同じ解を持つ。
    Decoderの列ロジット (..., K, T) は呼び出し側で (..., T, K) に転置する。
    """
    vocab_size = logits.shape[-1]

    logits = logits.reshape(-1, vocab_size)
    targets = targets.reshape(-1)

    m = np.max(
        logits.data,
        axis=-1,
        keepdims=True,
    )

    shifted = logits - Tensor(m)

    logsumexp = shifted.exp().sum(axis=-1).log() + Tensor(m.reshape(-1))

    rows = np.arange(logits.shape[0])
    correct_logits = logits[rows, targets]

    return (logsumexp - correct_logits).mean()
