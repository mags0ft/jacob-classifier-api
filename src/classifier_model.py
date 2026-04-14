"""
Handles the actual interactions with the PyTorch/HF Transformers model.
"""

from dataclasses import dataclass

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DistilBertForSequenceClassification,
)
import torch

from .config import HF_MODEL_NAME


@dataclass
class ModelSetup:
    name: str
    ls_label_idx: int
    chars_per_tok: int


MODEL = ModelSetup(HF_MODEL_NAME, 1, 4)

if torch.cuda.is_bf16_supported():
    preferred_dtype = torch.bfloat16
else:
    preferred_dtype = torch.float16

tokenizer = AutoTokenizer.from_pretrained(MODEL.name)
model: DistilBertForSequenceClassification = (
    AutoModelForSequenceClassification.from_pretrained(
        MODEL.name, dtype=preferred_dtype, device_map="auto", cache_dir="/app/models"
    )
)
model.eval()


def tokenize_text(text: str | list[str], truncate: bool = False):
    """
    Tokenizes a given string or list of strings of text.
    """

    return tokenizer(
        text.strip() if isinstance(text, str) else [t.strip() for t in text],
        truncation=truncate,
        padding="max_length",
        return_tensors="pt",
    ).to(model.device)


def rate_sequence(sequence) -> float:
    """
    Rates a sequence of tokens using the model; returns a score in percent.
    """

    with torch.no_grad():
        outputs = model(**sequence)

    probs = torch.softmax(outputs.logits, dim=-1)
    score = float(probs[0][MODEL.ls_label_idx])

    return round(score, 4)


def rate_sequences_batch(sequences: dict[str, list]) -> list[float]:
    """
    Rates a list of sequences at once and returns a list of scores.
    """

    with torch.no_grad():
        outputs = model(**sequences)

    probs = torch.softmax(outputs.logits, dim=-1)
    scores = probs[:, MODEL.ls_label_idx]

    return [round(s.item(), 4) for s in scores]


def get_number_of_tokens(sequence) -> int:
    """
    Returns the amount of tokens in a given sequence.
    """

    return len(sequence["input_ids"] if "input_ids" in sequence else -1)


def get_max_number_of_tokens() -> int:
    """
    Returns the maximum number of positional embeddings for the loaded model.
    """

    return model.config.max_position_embeddings
