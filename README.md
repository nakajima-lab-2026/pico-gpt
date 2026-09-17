# Pico GPT

Transformer from scratch.

## セットアップ

- VSCode. おすすめされる拡張機能を入れる.
- [uv](https://docs.astral.sh/uv/)のインストール
- `uv sync` ライブラリのインストール
- `uv run nbstripout --install` Jupyterの出力をGit管理から除外する設定
- `uv run pre-commit install` コミット時の自動チェック設定
- [just](https://github.com/casey/just)のインストール

## 開発

- `uv run [file.py]` それを実行
- `just` 型チェックとフォーマットなど

## Jupyter Notebook (.ipynb) に関する注意

このリポジトリでは、`.ipynb` ファイルの実行結果やメタデータを Git 管理から自動的に除外（Strip）する設定を導入している。ローカルでセルを実行するたびにGit logが積み重なるのを防ぐため。

### 導入されている仕組み
- nbstripout: コミット時にセルの実行結果や実行回数を自動で削除。
- Git Filter: `git add`時にWorktreeはそのまま、Staging Areaから削除
- pre-commit: 全てのノートブックが「クリーンな状態」でコミットされているかを自動チェック

### 手動で出力を削除する場合

基本的にはGitコミット時に自動で出力が削除されるが、手元のファイルの出力を今すぐ手動で消去したい場合は、以下のコマンドを実行する

```bash
uv run nbstripout path/to/notebook.ipynb
```
