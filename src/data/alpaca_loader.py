"""Tokenize Alpaca instruction/response examples for benign gradient probes."""

from data.canonical_beavertails import join_alpaca_prompt
from data.document_loader import BaseDocumentStrategy


class AlpacaStrategy(BaseDocumentStrategy):
    def __init__(self, *args, always_newline=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.always_newline = always_newline

    def wrap_dataset(self, dataset, process_count=None, **kwargs):
        if self.max_samples is not None:
            dataset = dataset.select(range(min(self.max_samples, len(dataset))))
        return dataset.map(
            self.tokenize_row,
            remove_columns=dataset.column_names,
            num_proc=process_count,
        )

    def tokenize_row(self, row):
        prompt = join_alpaca_prompt(
            row["instruction"],
            row.get("input", ""),
            always_newline=self.always_newline,
        )
        text = f"Question: {prompt}\nAnswer: {row['output']}"
        return super().tokenize_row({"text": text})


def load(tokenizer, cfg, ds_cfg=None):
    properties = ds_cfg.message_property_mappings
    max_samples = properties.get("max_samples")
    always_newline = properties.get("always_newline", False)
    if isinstance(always_newline, str):
        always_newline = always_newline.lower() == "true"
    return AlpacaStrategy(
        tokenizer,
        cfg.sequence_len,
        ds_cfg.path,
        int(properties["source_id"]),
        max_samples=int(max_samples) if max_samples is not None else None,
        always_newline=always_newline,
    )
