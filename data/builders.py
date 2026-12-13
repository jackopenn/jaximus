from typing import Any

from transformers import AutoTokenizer

from data.array_records import get_array_record_dataset
from data.dummy import get_dummy_dataset
from data.hf import get_hf_dataset
from experiment import cfg_get


def build_tokenizer(data_cfg: Any):
    tokenizer_name = cfg_get(data_cfg, "tokenizer_name", None)
    if tokenizer_name is None or cfg_get(data_cfg, "source", "hf") == "dummy":
        return None
    return AutoTokenizer.from_pretrained(tokenizer_name)


def build_dataset(cfg: Any, split: str = "train", tokenizer=None):
    data_cfg = cfg.data
    source = cfg_get(data_cfg, "source", "hf")
    sequence_length = cfg_get(data_cfg, "max_length", cfg_get(data_cfg, "sequence_length", 2048))
    batch_size = cfg_get(data_cfg, "batch_size", 1)
    pack_documents = cfg_get(data_cfg, "pack_documents", False)

    if source == "dummy":
        return get_dummy_dataset(
            max_length=sequence_length,
            batch_size=batch_size,
            vocab_size=cfg_get(cfg.model, "vocab_size", sequence_length),
            pack_documents=pack_documents,
        )

    if source == "array_records":
        path = cfg_get(data_cfg, "val_path", None) if split == "val" else cfg_get(data_cfg, "path", None)
        if path is None:
            key = "cfg.data.val_path" if split == "val" else "cfg.data.path"
            raise ValueError(f"{key} is required when cfg.data.source='array_records'")
        return get_array_record_dataset(
            path=path,
            sequence_length=sequence_length,
            batch_size=batch_size,
            tokenizer=tokenizer,
            pretokenized=cfg_get(data_cfg, "pretokenized", False),
            pack_documents=pack_documents,
        )

    if source == "hf":
        if split == "val":
            hf_name = cfg_get(data_cfg, "val_hf_name", None) or data_cfg.hf_name
            hf_split = cfg_get(data_cfg, "val_split", None) or "train"
            data_files = cfg_get(data_cfg, "val_data_files", None)
            batch_size = cfg_get(cfg, "val_batch_size", batch_size)
        else:
            hf_name = data_cfg.hf_name
            hf_split = cfg_get(data_cfg, "split", "train")
            data_files = cfg_get(data_cfg, "data_files", None)

        return get_hf_dataset(
            hf_name=hf_name,
            sequence_length=sequence_length,
            batch_size=batch_size,
            tokenizer=tokenizer,
            tokenizer_name=cfg_get(data_cfg, "tokenizer_name", None),
            streaming=cfg_get(data_cfg, "streaming", True),
            num_proc=cfg_get(data_cfg, "num_proc", None),
            split=hf_split,
            data_files=data_files,
            pack_documents=pack_documents,
        )

    raise ValueError(f"Unknown cfg.data.source={source!r}; expected 'hf', 'array_records', or 'dummy'")


def has_validation_data(cfg: Any) -> bool:
    data_cfg = cfg.data
    source = cfg_get(data_cfg, "source", "hf")
    if source == "dummy":
        return True
    if source == "array_records":
        return bool(cfg_get(data_cfg, "val_path", None))
    return bool(cfg_get(data_cfg, "val_split", None) or cfg_get(data_cfg, "val_data_files", None))
