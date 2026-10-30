# Kansai LoRA

「関西弁で答えて」と頼まなくても関西弁で答えるように、Gemma 3 1B を LoRA で矯正する。学習と生成は Apple Silicon の Mac だけ（mlx）。Windows ではデータと結果（`data/`・`results/`）を読むだけ。

```sh
uv run make_teacher.py     # 教師（Gemma 3 4B）に学習・検証用の質問を関西弁と標準語で答えさせる → data/kansai/, data/standard/（約28分）
uv run make_teacher.py --refilter  # 生成し直さず、選別の条件だけ変えて振り分け直す
uv run show_mask.py        # 学習データの1例で、どのトークンに損失が掛かるかを見る
uv run train.py kansai     # 関西弁の答えで LoRA → adapters/kansai/（損失の推移は results/loss_kansai.jsonl。1〜2分、メモリ約3.7GB）
uv run train.py standard   # 標準語の答えで LoRA（忘却の対照）→ adapters/standard/
uv run evaluate.py         # 評価の40問を6条件で答えさせる → results/answers.jsonl, results/summary.json（約19分）
uv run evaluate.py --rejudge  # 生成し直さず、判定の条件だけ変えて数え直す
uv run dump_layer.py       # 自前の実装との答え合わせ用に、学習の1歩目の値を書き出す → data/layer_check.npz, adapters/init/
```

結果は `kansai.ipynb` で見る。

学習の設定は他のアプリと違ってスクリプトではなく `lora_config.yaml` に書く。`mlx_lm.lora --config lora_config.yaml` と同じ形にしておき、自前の実装に置き換えるときも同じ設定で比べられるようにするため。

## ライブラリ（mlx-lm）に頼っている所

自前の実装に置き換えるときの単位。ファイルの形式（`data/*/train.jsonl` の `{"messages": [...]}` と、`adapters/<name>/` の `adapters.safetensors`・`adapter_config.json`）を守れば、`evaluate.py` はそのまま使える。

| 段 | 使っているもの | 中身 |
|---|---|---|
| モデルの読み込み | `mlx_lm.load`（`common.load_model`） | Gemma 3 の重みと設定を Hugging Face から読む。4bit の教師は読むときに量子化のまま |
| トークナイザ・会話の書式 | `tokenizer.apply_chat_template` | `<start_of_turn>user\n…<end_of_turn>\n<start_of_turn>model\n…<end_of_turn>` |
| 生成 | `mlx_lm.stream_generate`（`common.ask`） | greedy。止める印に `<end_of_turn>` を足している（下の注意） |
| LoRA の層の差し込み | `mlx_lm.lora.train_model` → `tuner/utils.py` の `linear_to_lora_layers` → `tuner/lora.py` の `LoRALinear` | `y = x W + scale · (x A) B`。A は一様乱数 ±1/√(入力次元)、B は 0 で初期化 |
| 損失マスク | `tuner/datasets.py` の `ChatDataset.process` と `tuner/trainer.py` の `default_loss` | 質問の部分のトークン数を `offset` にし、それより後ろだけでクロスエントロピーを平均する |
| 学習ループ・バッチ | `tuner/trainer.py` の `train`・`iterate_batches` | 長さで並べてからバッチを作り、`np.random.seed` で順番を混ぜる |
| 最適化 | `mlx.optimizers.Adam` | 既定で `bias_correction=False`（PyTorch の Adam と違い、最初の数歩の更新量が違う） |
| アダプタの保存・読み込み | `adapters.safetensors`・`adapter_config.json`、`tuner/utils.py` の `load_adapters` | A と B だけを保存する |

## 自前の実装との答え合わせ

`dump_layer.py` は `train.py` と同じ seed・同じ手順で LoRA を差し込み、学習データの1例目（`data/kansai/train.jsonl` の先頭）について1歩目の値を書き出す。

- モデル全体で比べる：`adapters/init/adapters.safetensors` が全部の LoRA の A・B の初期値（B は全部 0）。同じ初期値・同じ1例で、損失（`data/layer_check.npz` の `loss`、5.0968）が一致するかを見る。`adapters/` はコミットしないので、Mac で `dump_layer.py` を回して作る。逆に、自前で作った A・B を同じ名前で safetensors に保存し、`lora_config.yaml` の `resume_adapter_file` に指定すれば、mlx-lm をその初期値から学習させられる（`mlx_lm.lora.train_model` が `model.load_weights` で読む）
- 層1つで比べる：`data/layer_check.npz` に、最後の層（25 層目）の `self_attn.q_proj` の入力 `x`（1, 51, 1152）、戻ってきた勾配 `G`（1, 51, 1024）、`lora_a`（1152, 8）、`lora_b`（8, 1024）、`scale`（2.0）と、mlx-lm が計算した `grad_lora_a`・`grad_lora_b` が入っている。元の重み W はモデルから読む（mlx の `Linear.weight` は (出力, 入力) の形で、y = x Wᵀ）

数理ノートの式 grad_B = scale · (x A)ᵀ G を numpy で計算すると、mlx-lm の `grad_lora_b` と相対誤差 1e-6 未満で一致した。B = 0 なので grad_A = scale · xᵀ (G Bᵀ) は 0 で、mlx-lm でも 0（最初の1歩では A は動かない）。

学習全体を比べるときは、バッチの順番（`iterate_batches` が長さで並べてから `np.random.seed(0)` で混ぜる）と Adam の補正なし（下）もそろえる。

## mlx-lm で気をつけること

- `lora_parameters.scale` は既定で 20 の固定値で、論文の α/r ではない。r を変えて比べるときは scale も α/r に変える
- 既定の損失は全トークン。答えだけにするには `mask_prompt: true`
- 既定の学習回数（`iters`）は 1000。データが少ないと丸暗記になるので明記する
- `mlx-community/gemma-3-1b-it-bf16` は設定の止める印が `<eos>` だけで、`<end_of_turn>` の後も書き続ける。`tokenizer.add_eos_token("<end_of_turn>")` で直す
- Gemma 4 E2B（`mlx-community/gemma-4-e2b-it-4bit`）は既定で英語の思考（`<|channel>thought`）を書いてから答えるため、この実験では使わない
