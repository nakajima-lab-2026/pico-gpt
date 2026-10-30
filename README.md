# Pico GPT

**`numpy`しか使わないTransformer**

数理モデル：[次単語予測のための2層因果 Transformer](./refs/math_in_transformer.pdf)

## セットアップ

- VSCode: おすすめされる拡張機能を入れる
- [uv](https://docs.astral.sh/uv/) のインストール
- [just](https://github.com/casey/just) のインストール
- `just setup`（依存関係の同期、Git フィルター、コミット時に`just check`を走らせる Git フックの設定）

## 開発ワークフロー

- `xxx.ipynb`ファイルを置いてVSCodeで開く。右上のカーネル選択で`pico-gpt`を選んでコードをいろいろ試す
- まとまったロジックが書けたら`xxx.py`ファイルに清書する
- `cd apps/<app>`して、appのREADMEにあるコマンドでデータ準備・学習・推論を実行
- `just` コードフォーマット・Lint・型チェック・テスト（`just fix`・`just check`・`just test`で個別にも実行できる）
- アプリケーションによらない共通ロジックは `src/pico_gpt`以下

## アプリ

| app | タスク | モデル |
|---|---|---|
| [school_decoder](./apps/school_decoder) | 学校生活の簡易英文を文頭の語に続けて生成する | Decoder |
| [command_detector](./apps/command_detector) | 英語のテキストがLinuxコマンドかどうかを判定する | Encoder |
| [datetime_format](./apps/datetime_format) | 英語の日付表記を`YYYY-MM-DD`に変換する | Encoder-Decoder |
| [kansai_lora](./apps/kansai_lora) | 指示しなくても関西弁で答えるように、Gemma 3 1B を LoRA で矯正する（学習と生成は Apple Silicon の Mac だけ。mlx-lm を使う） | Gemma 3 1B ＋ LoRA |

## Jupyter Notebookに関する注意

このリポジトリでは、`.ipynb` ファイルの実行結果やメタデータを Git 管理から自動的に除外する設定を導入している。

Git Filter (`nbstripout`): `git add` / `git commit` 時に手元（Working Tree）の表示はそのまま維持しつつ、Git の管理対象（Staging Area）からのみ出力を自動的に除外する。手元の実行結果やグラフが消えることはない。

### 手動で出力を削除する場合

基本的にはGitコミット時に自動で出力が削除されるが、手元のファイルの出力を今すぐ手動で消去したい場合は、以下のコマンドを実行する

```bash
uv run nbstripout path/to/notebook.ipynb
```
