# Command Detector

英語のテキストがLinuxコマンドかどうかを判定する

```sh
uv run prepare_data.py
uv run train.py transformer # 比較用に no_attention / bag も選べる
uv run inference.py "ls -la" "list files"
```
