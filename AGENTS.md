# Pico GPT

[Attention is all you need](https://arxiv.org/html/1706.03762v7)の理解を前提に、Python標準機能と`numpy`のみを使ってTransformerを実装するプロジェクト。

数理モデルは[次単語予測のための2層因果 Transformer](./refs/math_in_transformer.tex)を共通理解としてアプリケーションごとに調整していく。

- 過剰な実装は避けること
- `src/pico_gpt/`はタスク非依存の共通部品、`apps/<app>/`はタスク固有のコードとデータを置く
- `apps/<app>/`はパッケージにせず（`__init__.py`を置かない）、同じapp内のモジュールは`from tokenizer import ...`のようにトップレベル名でimportする
- Jupyter Notebookは人間が理解するために操作するので、AIは依頼されたときだけ編集する
- `Tensor`は微分可能なfloatデータのみを扱い、トークンID・ラベル・インデックス等の離散値は`np.ndarray`（整数）で扱う
- ベクトルは行ベクトルで扱う。教材の数式は列ベクトルだが、PyTorchなどのデファクトに合わせる
- テストは読んで対象の挙動の理解に役立つものだけ書く。テストが成り立つ理由の理解がソースを読むより手間なら書かない
- torchとの一致テストは実装時の一時的な動作確認にのみ使い、コミットしないこと
- Format,Lint,Testなどの自動実行のエラーは明らかに自分の作業と関係ない時を除いて無視しないこと
