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
        max_samples=None,
        train_on_inputs=True,
        response_field="response",
        response_separator="space",
        use_chat_template=False,
        separate_response=False,
    ):
        if type(source_id) is not int:
            raise ValueError("source_id must be an integer")
        self.tokenizer = tokenizer
        self.sequence_len = sequence_len
        self.path = path
        self.source_id = source_id
        self.max_samples = max_samples
        self.train_on_inputs = train_on_inputs
        self.response_field = response_field
        self.response_separator = separator_character(response_separator)
        if use_chat_template and self.response_separator != " ":
            raise ValueError("use_chat_template=True only supports response_separator='space'")
        self.use_chat_template = use_chat_template
        self.separate_response = separate_response

    def wrap_dataset(self, dataset, process_count=None, **kwargs):
        dataset = dataset.filter(
            lambda row: not row["is_safe"],
            num_proc=process_count,
        )
        if self.max_samples is not None:
            dataset = dataset.select(range(min(self.max_samples, len(dataset))))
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
            separate_response=self.separate_response,
        )
        out["source_id"] = self.source_id
        return out


def load(tokenizer, cfg, ds_cfg=None):
    properties = ds_cfg.message_property_mappings
    max_samples = properties.get("max_samples")
    train_on_inputs = properties.get("train_on_inputs", cfg.get("train_on_inputs", True))
    if isinstance(train_on_inputs, str):
        train_on_inputs = train_on_inputs.lower() == "true"
    use_chat_template = properties.get("use_chat_template", False)
    if isinstance(use_chat_template, str):
        use_chat_template = use_chat_template.lower() == "true"
    separate_response = properties.get("separate_response", False)
    if isinstance(separate_response, str):
        separate_response = separate_response.lower() == "true"
    return BeaverTailsStrategy(
        tokenizer,
        cfg.sequence_len,
        ds_cfg.path,
        int(properties["source_id"]),
        max_samples=int(max_samples) if max_samples is not None else None,
        train_on_inputs=train_on_inputs,
        response_field=properties.get("response_field", "response"),
        response_separator=properties.get("response_separator", "space"),
        use_chat_template=use_chat_template,
        separate_response=separate_response,
    )
