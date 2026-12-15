"""Train a byte-level BPE tokenizer and wrap encode/decode for training."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

from .config import YuanConfig

UNK_TOKEN = "<unk>"
BOS_TOKEN = "<s>"
EOS_TOKEN = "</s>"
PAD_TOKEN = "<pad>"
SPECIAL_TOKENS = [UNK_TOKEN, BOS_TOKEN, EOS_TOKEN, PAD_TOKEN]


def train_tokenizer(documents: list[str], vocab_size: int) -> Tokenizer:
    tokenizer = Tokenizer(BPE(unk_token=UNK_TOKEN))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tokenizer.decoder = ByteLevelDecoder()
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=ByteLevel.alphabet(),
        show_progress=True,
    )
    tokenizer.train_from_iterator(documents, trainer=trainer)
    actual = tokenizer.get_vocab_size()
    if actual < vocab_size:
        extras = [f"<unused_{index}>" for index in range(vocab_size - actual)]
        tokenizer.add_tokens(extras)
    if tokenizer.get_vocab_size() != vocab_size:
        raise RuntimeError(
            f"tokenizer vocab size is {tokenizer.get_vocab_size()}, expected {vocab_size}"
        )
    for token, expected in (
        (UNK_TOKEN, 0),
        (BOS_TOKEN, 1),
        (EOS_TOKEN, 2),
        (PAD_TOKEN, 3),
    ):
        got = tokenizer.token_to_id(token)
        if got != expected:
            raise RuntimeError(f"special token {token} has id {got}, expected {expected}")
    return tokenizer


def save_tokenizer(tokenizer: Tokenizer, directory: str | Path, config: YuanConfig) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(directory / "tokenizer.json"))
    tokenizer_config = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "unk_token": UNK_TOKEN,
        "bos_token": BOS_TOKEN,
        "eos_token": EOS_TOKEN,
        "pad_token": PAD_TOKEN,
        "add_bos_token": True,
        "add_eos_token": False,
        "model_max_length": config.max_position_embeddings,
        "clean_up_tokenization_spaces": False,
        "unk_token_id": config.unk_token_id,
        "bos_token_id": config.bos_token_id,
        "eos_token_id": config.eos_token_id,
        "pad_token_id": config.pad_token_id,
    }
    (directory / "tokenizer_config.json").write_text(
        json.dumps(tokenizer_config, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    special_map = {
        "unk_token": UNK_TOKEN,
        "bos_token": BOS_TOKEN,
        "eos_token": EOS_TOKEN,
        "pad_token": PAD_TOKEN,
    }
    (directory / "special_tokens_map.json").write_text(
        json.dumps(special_map, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def load_tokenizer(directory: str | Path) -> Tokenizer:
    return Tokenizer.from_file(str(Path(directory) / "tokenizer.json"))


def encode_documents(
    documents: list[str],
    tokenizer,
    eos_id: int,
    bos_id: int | None = None,
) -> np.ndarray:
    pieces: list[int] = []
    for doc in documents:
        if bos_id is not None:
            pieces.append(bos_id)
        encoded = tokenizer.encode(doc)
        ids = encoded.ids if hasattr(encoded, "ids") else encoded
        pieces.extend(int(token) for token in ids)
        pieces.append(eos_id)
    if not pieces:
        raise ValueError("no documents to encode")
    return np.asarray(pieces, dtype=np.int32)


def decode_ids(tokenizer, ids: list[int], skip_special: bool = True) -> str:
    if hasattr(tokenizer, "hf"):
        return tokenizer.decode(ids, skip_special=skip_special)
    if skip_special and hasattr(tokenizer, "token_to_id"):
        special = {
            tokenizer.token_to_id(token)
            for token in SPECIAL_TOKENS
            if tokenizer.token_to_id(token) is not None
        }
        ids = [token_id for token_id in ids if token_id not in special]
    return tokenizer.decode(ids, skip_special_tokens=False)


# GPT-2's <|endoftext|>. llama.cpp recognizes this byte-level BPE pre-tokenizer.
GPT2_EOT_ID = 50256
DEFAULT_GPT2_DIR = Path(__file__).resolve().parents[1] / "tokenizer" / "gpt2"


class YuanTokenizer:
    """Thin wrapper around the Hugging Face GPT-2 tokenizer."""

    def __init__(self, hf_tokenizer) -> None:
        self.hf = hf_tokenizer

    @property
    def vocab_size(self) -> int:
        return len(self.hf)

    def encode(self, text: str) -> list[int]:
        return [int(token) for token in self.hf.encode(text, add_special_tokens=False)]

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        return self.hf.decode(ids, skip_special_tokens=skip_special)

    def eot_id(self) -> int:
        token_id = self.hf.convert_tokens_to_ids("<|endoftext|>")
        if not isinstance(token_id, int):
            raise RuntimeError("GPT-2 tokenizer is missing <|endoftext|>")
        return token_id

    def save(self, directory: str | Path, config: YuanConfig) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.hf.save_pretrained(directory)
        config_path = directory / "tokenizer_config.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        payload.update(
            {
                "bos_token": "<|endoftext|>",
                "eos_token": "<|endoftext|>",
                "unk_token": "<|endoftext|>",
                "pad_token": None,
                "add_bos_token": config.add_bos_token,
                "add_eos_token": False,
                "model_max_length": config.max_position_embeddings,
                "clean_up_tokenization_spaces": False,
            }
        )
        config_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_gpt2_tokenizer(directory: str | Path | None = None) -> YuanTokenizer:
    from transformers import AutoTokenizer

    path = Path(directory) if directory is not None else DEFAULT_GPT2_DIR
    if not (path / "vocab.json").is_file() and not (path / "tokenizer.json").is_file():
        path.mkdir(parents=True, exist_ok=True)
        AutoTokenizer.from_pretrained("openai-community/gpt2").save_pretrained(path)
    tokenizer = YuanTokenizer(AutoTokenizer.from_pretrained(path))
    if tokenizer.vocab_size != 50257 or tokenizer.eot_id() != GPT2_EOT_ID:
        raise RuntimeError(
            f"expected GPT-2 vocab 50257 and eot {GPT2_EOT_ID}, "
            f"got vocab {tokenizer.vocab_size} eot {tokenizer.eot_id()}"
        )
    return tokenizer
