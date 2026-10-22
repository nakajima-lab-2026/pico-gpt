# School Decoder

学校生活についての7語の簡易英文を学習し、文頭の語を含めて14語の文を生成する。

生成時は直近の最大6語を入力し、学習済みの次単語分布とtop-p（0.9）で1語ずつサンプリングする。
8語目は2〜7語目、9語目は3〜8語目を入力する。各入力の位置は先頭から振り直す。
既存の学習済み重みをそのまま使用できる。

```sh
uv run train.py # 1,000文で学習。5k・10kも選べる
uv run generate.py i teacher my
```

データ量と学習回数の比較（結果は`data_size.ipynb`で見る）

```sh
uv run prepare_data.py # 5k・10kを作る
uv run data_size.py # 6通りを学習してdata/runs/に書き出す。全部で30〜40分。uv run data_size.py 1k --decay 0 のように絞れる
uv run generate.py --weights data/runs/10k/no_decay/weights_best.npz i teacher my
```
