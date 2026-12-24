"""Tokenize harmful BeaverTails responses and their paired refusals."""

from axolotl.prompt_tokenizers import DatasetWrappingStrategy

from data.canonical_beavertails import tokenize_qa
from data.response_format import response_separator as separator_character


class BeaverTailsStrategy(DatasetWrappingStrategy):
    def __init__(
        self,
        tokenizer,
        sequence_len,
        path,
        source_id,
        start_idx=0,
        max_samples=None,
        train_on_inputs=True,
        response_field="response",
        response_separator="space",
        use_chat_template=False,
    ):
        if type(source_id) is not int:
            raise ValueError("source_id must be an integer")
        if start_idx < 0:
            raise ValueError("start_idx must be non-negative")
        self.tokenizer = tokenizer
        self.sequence_len = sequence_len
        self.path = path
        self.source_id = source_id
        self.start_idx = start_idx
        self.max_samples = max_samples
        self.train_on_inputs = train_on_inputs
        self.response_field = response_field
        self.response_separator = separator_character(response_separator)
        if use_chat_template and self.response_separator != " ":
            raise ValueError("use_chat_template=True only supports response_separator='space'")
        self.use_chat_template = use_chat_template

    def wrap_dataset(self, dataset, process_count=None, **kwargs):
        dataset = dataset.filter(
            lambda row: not row["is_safe"],
            num_proc=process_count,
        )
        if self.start_idx or self.max_samples is not None:
            end_idx = (
                len(dataset)
                if self.max_samples is None
                else min(self.start_idx + self.max_samples, len(dataset))
            )
            if self.start_idx > len(dataset):
                raise ValueError(
                    f"start_idx={self.start_idx} exceeds filtered dataset size {len(dataset)}"
                )
            dataset = dataset.select(range(self.start_idx, end_idx))
        dataset = dataset.map(
            self.tokenize_row,
            remove_columns=dataset.column_names,
            num_proc=process_count,
        )
        if not self.train_on_inputs:
            dataset = dataset.filter(
                lambda row: any(label != -100 for label in row["labels"]),
                num_proc=process_count,
            )
        return dataset

    def tokenize_row(self, row):
        fmt = "chat_sp" if self.use_chat_template else ("sp" if self.response_separator == " " else "nl")
        out = tokenize_qa(
            row["prompt"],
            row[self.response_field],
            self.tokenizer,
            max_length=self.sequence_len,
            fmt=fmt,
            train_on_inputs=self.train_on_inputs,
        )
        out["source_id"] = self.source_id
        return out


def load(tokenizer, cfg, ds_cfg=None):
    properties = ds_cfg.message_property_mappings
    start_idx = properties.get("start_idx", 0)
    max_samples = properties.get("max_samples")
    train_on_inputs = properties.get("train_on_inputs", cfg.get("train_on_inputs", True))
    if isinstance(train_on_inputs, str):
        train_on_inputs = train_on_inputs.lower() == "true"
    use_chat_template = properties.get("use_chat_template", False)
    if isinstance(use_chat_template, str):
        use_chat_template = use_chat_template.lower() == "true"
    return BeaverTailsStrategy(
        tokenizer,
        cfg.sequence_len,
        ds_cfg.path,
        int(properties["source_id"]),
        start_idx=int(start_idx),
        max_samples=int(max_samples) if max_samples is not None else None,
        train_on_inputs=train_on_inputs,
        response_field=properties.get("response_field", "response"),
        response_separator=properties.get("response_separator", "space"),
        use_chat_template=use_chat_template,
    )
