# Datetime Format

英語の日付表記を`YYYY-MM-DD`に変換する

```sh
uv run prepare_data.py
uv run train.py attention # 比較用に bottleneck も選べる
uv run inference.py "march 5, 2021" "the 3rd of july, 1999"
```
