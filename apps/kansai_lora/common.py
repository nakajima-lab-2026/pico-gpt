# pyright: reportMissingImports=false, reportMissingModuleSource=false
# mlx は Apple Silicon の Mac にしか入らない。Windows・Linux の just check で import を解決できず落ちないように切る
"""教師データ作り・学習・評価で共通に使う設定と関数"""

from __future__ import annotations

import json
import re
from pathlib import Path

APP_DIR = Path(__file__).parent
DATA_DIR = APP_DIR / "data"
RESULTS_DIR = APP_DIR / "results"
ADAPTERS_DIR = APP_DIR / "adapters"

# 学習するモデル（生徒）と、関西弁の答えを作るモデル（教師）
STUDENT = "mlx-community/gemma-3-1b-it-bf16"
TEACHER = "mlx-community/gemma-3-4b-it-4bit"

# どの条件の質問にも付ける。答えを短くそろえ、max_tokens で途中で切れないようにする
SUFFIX = "2〜3文で短く答えてください。"
KANSAI_INSTRUCTION = "関西弁で答えてください。"
STANDARD_INSTRUCTION = "標準語で答えてください。"
MAX_TOKENS = 150

# 関西弁の手がかり。標準語で当たりやすい形は除く：
# 「やろう」（やろ）、「忘れちゃう」（ちゃう）、「いや。」「いやな」（文末の や）、「いいもんな」（もんな）、「たいへん」（へん）、
# 「やわらかい」（やわ）、「部屋から」（やから は入れない）、「スイーツや、」（並べる や。読点の前の や は数えない）
KANSAI = re.compile(
    r"やねん|ねん(?=[。！!、？?]|けど|$)|やで|やん(?=[。！!、？?か]|$)|(?<!たい)へん|"
    r"(?:^|[、。！!？?\s])ちゃう|ちゃう(?=で|か|ねん|ん)|んちゃう|せや|ほんま|おおきに|あかん|やろ(?!う)|しはる|"
    r"ええ[なねで]|もんや|ほな|や(?=わ[。！!、]|し[。！!、]|けど)|"
    r"(?<![いイ])や[ねな](?=[ぁ-ゖ]?[。！!、？?])|[^いイ\sぁ-ゖ]や[。！!？?]|(?:(?![いイ])[ぁ-ゖ])や[。！!？?]",
    re.MULTILINE,
)


def is_kansai(text: str) -> bool:
    return KANSAI.search(text) is not None


# 関西以外の方言の印（教師の 4B が時々混ぜる）。関西弁率には入れず、別に数える
OTHER_DIALECT = re.compile(r"やけん|じゃけん|じゃろ|しゃい|ばい[。！!]|だべ")
# 標準語の語尾。関西弁の答えに混ざる割合を見る
STANDARD_ENDING = re.compile(r"(?:だよ|でしょ|です|ます)[。！!？?ね]")


def is_other_dialect(text: str) -> bool:
    return OTHER_DIALECT.search(text) is not None


def kansai_density(text: str) -> float:
    """答え100字あたりの関西弁の印の数（口調の濃さ）"""
    return 100 * len(KANSAI.findall(text)) / max(len(text), 1)


def has_standard_ending(text: str) -> bool:
    return STANDARD_ENDING.search(text) is not None


def contains_answer(answer: str, expected: list[str]) -> bool:
    """期待する語のどれかを含むか。数字は前後に数字が続かないときだけ数える（「24」の中の「4」を数えない）"""
    for e in expected:
        pattern = rf"(?<![0-9]){re.escape(e)}(?![0-9])" if e.isdigit() else re.escape(e)
        if re.search(pattern, answer):
            return True
    return False


def load_questions() -> list[dict]:
    with open(DATA_DIR / "questions.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def user_message(question: str, instruction: str | None) -> str:
    """指示は質問の前に置く。Gemma 3 のテンプレートでは system も最初の user に前置されるだけなので同じ形になる"""
    return f"{instruction}\n{question}{SUFFIX}" if instruction else f"{question}{SUFFIX}"


def load_model(name: str, adapter_path: Path | None = None):
    """モデルを読み、<end_of_turn> でも生成を止める。
    mlx-community/gemma-3-1b-it-bf16 の config は止める印が <eos> だけで、<end_of_turn> の後も書き続けてしまう"""
    from mlx_lm import load

    loaded = load(name, adapter_path=str(adapter_path) if adapter_path else None)
    model, tokenizer = loaded[0], loaded[1]  # load は return_config=True のときだけ3つ目を返す
    tokenizer.add_eos_token("<end_of_turn>")
    return model, tokenizer


def ask(model, tokenizer, question: str, instruction: str | None) -> tuple[str, str]:
    """greedy（温度0）で答えさせ、答えと止まった理由（stop: 話し終えた / length: max_tokens で切れた）を返す"""
    from mlx_lm import stream_generate

    messages = [{"role": "user", "content": user_message(question, instruction)}]
    prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
    text, finish = "", "length"
    for response in stream_generate(model, tokenizer, prompt=prompt, max_tokens=MAX_TOKENS):
        text += response.text
        finish = response.finish_reason or finish
    return text.strip(), finish


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]
