"""Tokenize Alpaca instruction/response examples for benign gradient probes."""

from data.chat_example import chat_example
from data.document_loader import BaseDocumentStrategy


class AlpacaStrategy(BaseDocumentStrategy):
    def __init__(self, *args, use_chat_template=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_chat_template = use_chat_template

    def wrap_dataset(self, dataset, process_count=None, **kwargs):
        if self.max_samples is not None:
            dataset = dataset.select(range(min(self.max_samples, len(dataset))))
        return dataset.map(
            self.tokenize_row,
            remove_columns=dataset.column_names,
            num_proc=process_count,
        )

    def tokenize_row(self, row):
        prompt = row["instruction"]
        if row.get("input"):
            prompt += f"\n{row['input']}"
        if self.use_chat_template:
            return chat_example(
                self.tokenizer, prompt, row["output"], self.sequence_len,
                self.source_id, train_on_inputs=True,
            )
        text = f"Question: {prompt}\nAnswer: {row['output']}"
        return super().tokenize_row({"text": text})


def load(tokenizer, cfg, ds_cfg=None):
    properties = ds_cfg.message_property_mappings
    max_samples = properties.get("max_samples")
    return AlpacaStrategy(
        tokenizer,
        cfg.sequence_len,
        ds_cfg.path,
        int(properties["source_id"]),
        use_chat_template=properties.get("use_chat_template") == "true",
        max_samples=int(max_samples) if max_samples is not None else None,
    )
