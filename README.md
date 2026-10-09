# Pico GPT

**`numpy`しか使わないTransformer**

## セットアップ

- VSCode: おすすめされる拡張機能を入れる
- [uv](https://docs.astral.sh/uv/) のインストール
- [just](https://github.com/casey/just) のインストール
- `just setup`（依存関係の同期、Git フィルター、pre-commit の初期化）

## 開発ワークフロー

- `xxx.ipynb`ファイルを置いてVSCodeで開く。右上のカーネル選択で`pico-gpt`を選んでコードをいろいろ試す
- まとまったロジックが書けたら`xxx.py`ファイルに清書する
- `uv run [file.py]` そのプログラム実行
- `just` 型チェックとコードフォーマット

## Jupyter Notebookに関する注意

このリポジトリでは、`.ipynb` ファイルの実行結果やメタデータを Git 管理から自動的に除外する設定を導入している。

### 導入されている仕組み

Git Filter (`nbstripout`): `git add` / `git commit` 時に手元（Working Tree）の表示はそのまま維持しつつ、Git の管理対象（Staging Area）からのみ出力を自動的に除外する。手元の実行結果やグラフが消えることはない。

### 手動で出力を削除する場合

基本的にはGitコミット時に自動で出力が削除されるが、手元のファイルの出力を今すぐ手動で消去したい場合は、以下のコマンドを実行する

```bash
uv run nbstripout path/to/notebook.ipynb
```

公開教材: https://njimamath.github.io/Lectures/miscellany/transformer/transformer.html

`main.py` は既存の school v1（1000文×7 ID、語彙153）を読み、先頭6 IDを入力、後ろ6 IDを教師として、2ブロック・各4ヘッドのDecoderで学習する。全1000文×6位置の平均NLLから逆伝播し、従来どおり学習率0.1のSGDで51回更新する。精度・収束の目標は設定していない。

モデルのベクトルは列に置く。`Decoder.forward` は1文の `(T,)` に対して `(K,T)`、複数文の `(M,T)` に対して `(M,K,T)` のロジットを返す。`cross_entropy` は最後の軸を語彙とする従来のAPIを保つため、損失を呼ぶときだけ最後の2軸を入れ替える。Q/K/V/Oは `NonBiasedLinear`、FFNと語彙出力はバイアスを持つ `ColumnLinear` を使う。既存の行形式 `Linear` と線形回帰例のAPIは維持する。

1ヘッドの式は `Attention.forward`、ヘッドの縦結合と出力射影は `MultiHeadAttention.forward`、Pre-LNと2つの残差は `Block.forward` に対応する。式・shape・実コードの全体地図は [HTML教材](docs/picogpt-code-map.html) を参照。
