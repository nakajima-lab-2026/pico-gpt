# Pico GPT

[Attention is all you need](https://arxiv.org/html/1706.03762v7)の理解を前提に、Python標準機能と`numpy`のみを使ってTransformerを実装するプロジェクト。

- 過剰な実装は避ける。
- Jupyter Notebookで実験した後`.py`ファイルに整理する
- `Tensor`は微分可能なfloatデータのみを扱い、トークンID・ラベル・インデックス等の離散値は`np.ndarray`（整数）で扱う。
