# School Decoder

学校生活についての簡易英文で次単語予測を学習し、文頭の語に続けて文を生成するDecoder。[共通の数理モデル](../../refs/math_in_transformer.tex)をほぼそのまま使う。

## モデル

`Decoder`（因果マスク付きの自己注意だけ）を使う。生成は文頭の語を含めて14語になるまで、top-p（0.9）で1語ずつサンプリングする。入力は直近の最大`config.seq_len`語（現在の7語の学習データでは6語）に限定し、各入力の位置は先頭から振り直す。

学習はエポックごとにシャッフルしたミニバッチのSGDに、weight decayを加える。weight decayの効果は`weight-decay.ipynb`で調べている。

## データ

`data/school_vocab_v1.json`（153語）と`data/school_sentences_v1.jsonl`（1,000文）。文法を単純化した7語の英文で、規則は語彙ファイルの`rules`にある。

- 全て小文字。名詞は単数形、動詞は`be`も含めて原形だけで、冠詞は使わない
- 時制は`yesterday`・`tomorrow`などの語だけで表す
- 句読点は語彙に含めず、Tokenizerは英字の連続だけを語として取り出す

1/10をvalにする（seed固定）。
