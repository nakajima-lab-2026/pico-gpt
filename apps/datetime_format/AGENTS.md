# Datetime Format

英語の日付表記を`YYYY-MM-DD`に変換するEncoder-Decoder。原論文の構成（cross-attention）を学ぶための題材。

## モデル

`EncoderDecoder`を使う。Decoderの各ブロックは、自己注意（causal）→ Encoderの出力へのcross-attention → FFNの順。学習はteacher forcing、推論はgreedy decoding。出力は常に10文字なのでEOSは使わない。

| architecture | Decoderが参照するもの | 分かること |
|---|---|---|
| `attention` | Encoderの全位置の出力 | 基準 |
| `bottleneck` | Encoderの出力をPAD以外で平均した1本のベクトル | 入力を固定長のベクトルに潰すとどうなるか（Attention登場以前のseq2seq）。パラメータは`attention`と同一 |

## データ

`uv run prepare_data.py`で、Python標準の`datetime`から合成する（seed固定）。入力は小文字で次の10書式（例は2021-03-05）。

| # | 書式 | 例 |
|---:|---|---|
| 0 | `{month} {day}, {year}` | march 5, 2021 |
| 1 | `{mon} {day}, {year}` | mar 5, 2021 |
| 2 | `{day} {month} {year}` | 5 march 2021 |
| 3 | `{day} {mon} {year}` | 5 mar 2021 |
| 4 | `{month} {dayth}, {year}` | march 5th, 2021 |
| 5 | `the {dayth} of {month}, {year}` | the 5th of march, 2021 |
| 6 | `{weekday}, {month} {day}, {year}` | friday, march 5, 2021 |
| 7 | `{wkd}, {day} {mon} {year}` | fri, 5 mar 2021 |
| 8 | `{m}/{day}/{year}` | 3/5/2021 |
| 9 | `{year}{mm}{dd}` | 20210305 |

数字だけの書式は米国式（月/日）に統一し、日と月の入れ替わりで曖昧になる書式は混ぜない。

| ファイル | group | 件数 | 内容 |
|---|---|---:|---|
| `train.jsonl` | `train` | 50,000 | 1950〜2029年。書式ごとに1つの月（書式iでは月i+1）を除く |
| `val.jsonl` | `iid` | 1,000 | trainと同じ分布 |
| `test.jsonl` | `iid` | 1,000 | trainと同じ分布 |
| | `unseen_year` | 1,000 | 2030〜2099年。年の数字を丸暗記ではなくコピーできているか |
| | `unseen_combo` | 1,000 | trainから除いた書式と月の組み合わせ。書式と月を別々に学べているか |

val・testのテキストはtrainと重複しない。
