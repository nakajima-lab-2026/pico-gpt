# School Decoder

学校生活についての簡易英文で次単語予測を学習し、文頭の語に続けて文を生成するDecoder。[共通の数理モデル](../../refs/math_in_transformer.tex)をほぼそのまま使う。

## モデル

`Decoder`（因果マスク付きの自己注意だけ）を使う。生成は文頭の語を含めて14語になるまで、top-p（0.9）で1語ずつサンプリングする。入力は直近の最大`config.seq_len`語（現在の7語の学習データでは6語）に限定し、各入力の位置は先頭から振り直す。

学習はエポックごとにシャッフルしたミニバッチのSGDに、weight decayを加える。weight decayの効果は`weight-decay.ipynb`で調べている。

## データ

`data/school_vocab.json`（153語）と`data/school_1k.jsonl`（1,000文）。文法を単純化した7語の英文で、規則は語彙ファイルの`rules`にある。

`data/school_5k.jsonl`（5,000文）と`data/school_10k.jsonl`（10,000文）は`uv run prepare_data.py`が1kの13テンプレートを文型として書き起こし、1kの1,000文に新しい文を足して作る（seed固定で毎回同じ。1k ⊂ 5k ⊂ 10k。gitには入れない）。語彙と7語の規則は1kと同じだが、作れる文の数がテンプレートで違うため、テンプレートの比率は1kと揃わない。

- 全て小文字。名詞は単数形、動詞は`be`も含めて原形だけで、冠詞は使わない
- 時制は`yesterday`・`tomorrow`などの語だけで表す
- 句読点は語彙に含めず、Tokenizerは英字の連続だけを語として取り出す

1kの1/10をvalにする（seed固定）。5k・10kで学習するときもvalはこの同じ100文で、trainからは除く。データ量を変えても同じvalでNLLを比べるため。

## データ量と学習回数の比較

`data_size.py`は、データ量（1k / 5k / 10k）とweight decay（0 / 0.01）を変えて学習し、valのNLLが最小になる学習回数（過学習の手前）を比べる。設定は`train.py`と独立にスクリプトに直書きする（d_model 32・4ヘッド、ミニバッチ100文、50 stepごとに評価、valが1,000 step更新されなければ停止）。結果は`data_size.ipynb`で見る。

- `uv run data_size.py`で`data/runs/<データ量>/<no_decay|decay_0.01>/`に、valが最小だった時点の重み（`weights_best.npz`）、止めた時点の重み（`weights_last.npz`）、設定と推移（`history.json`）を書き出す（gitには入れない）
