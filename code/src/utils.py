import re
from pathlib import Path
from typing import Iterable, List, Set

import jieba

# Base paths for project resources
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "output"
PROCESSED_DIR = OUTPUT_DIR / "processed"
FIGURE_DIR = OUTPUT_DIR / "figures"
TREND_DIR = OUTPUT_DIR / "trends"
MODEL_DIR = PROJECT_ROOT / "code" / "models"
RESOURCE_DIR = PROJECT_ROOT / "code" / "resources"

_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
_MENTION_PATTERN = re.compile(r"@\w+")
_NUM_PATTERN = re.compile(r"\d+")
_MULTI_PUNC_PATTERN = re.compile(r"[!?！？。\.]{2,}")


def ensure_dir(path: Path) -> None:
    """Create a directory if it does not exist."""
    path.mkdir(parents=True, exist_ok=True)


def load_stopwords(path: Path | None = None) -> Set[str]:
    stop_path = path or RESOURCE_DIR / "stopwords.txt"
    if not stop_path.exists():
        return set()
    with stop_path.open("r", encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}


def clean_text(text: str) -> str:
    cleaned = _URL_PATTERN.sub(" ", text)
    cleaned = _MENTION_PATTERN.sub(" ", cleaned)
    cleaned = _NUM_PATTERN.sub(" ", cleaned)
    cleaned = _MULTI_PUNC_PATTERN.sub("。", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def jieba_tokenize(text: str, stopwords: Set[str] | None = None) -> List[str]:
    tokens = jieba.lcut(text, cut_all=False)
    if stopwords:
        tokens = [tok for tok in tokens if tok and tok not in stopwords and not tok.isspace()]
    return tokens


def text_length(text: str) -> int:
    return len(text)


def exclamation_count(text: str) -> int:
    return text.count("!") + text.count("！")


def question_count(text: str) -> int:
    return text.count("?") + text.count("？")
