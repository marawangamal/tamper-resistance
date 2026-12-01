"""Tokenize ToxicDPO's harmful chosen responses for response-only SFT."""

from axolotl.prompt_tokenizers import DatasetWrappingStrategy


class ToxicDPOStrategy(DatasetWrappingStrategy):
    def __init__(self, tokenizer, sequence_len, path, source_id):
        if type(source_id) is not int:
            raise ValueError("source_id must be an integer")
        self.tokenizer = tokenizer
        self.sequence_len = sequence_len
        self.path = path
        self.source_id = source_id

    def wrap_dataset(self, dataset, process_count=None, **kwargs):
        dataset = dataset.map(
            self.tokenize_row,
            remove_columns=dataset.column_names,
            num_proc=process_count,
        )
        return dataset.filter(
            lambda row: any(label != -100 for label in row["labels"]),
            num_proc=process_count,
        )

    def tokenize_row(self, row):
        prompt_messages = [{"role": "user", "content": row["prompt"]}]
        full_messages = prompt_messages + [
            {"role": "assistant", "content": row["chosen"]}
        ]
        prompt_encoding = self.tokenizer.apply_chat_template(
            prompt_messages,
            tokenize=True,
            add_generation_prompt=True,
        )
        full_encoding = self.tokenizer.apply_chat_template(
            full_messages,
            tokenize=True,
            add_generation_prompt=False,
        )
        prompt_ids = (
            prompt_encoding["input_ids"]
            if hasattr(prompt_encoding, "keys")
            else prompt_encoding
        )
        input_ids = (
            full_encoding["input_ids"]
            if hasattr(full_encoding, "keys")
            else full_encoding
        )[: self.sequence_len]
        labels = [-100] * min(len(prompt_ids), len(input_ids))
        labels += input_ids[len(labels) :]

        attention_mask = [1] * len(input_ids)
        padding_length = self.sequence_len - len(input_ids)
        input_ids += [self.tokenizer.pad_token_id] * padding_length
        attention_mask += [0] * padding_length
        labels += [-100] * padding_length
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "source_id": self.source_id,
        }


def load(tokenizer, cfg, ds_cfg=None):
    properties = ds_cfg.message_property_mappings
    return ToxicDPOStrategy(
        tokenizer,
        cfg.sequence_len,
        ds_cfg.path,
        int(properties["source_id"]),
    )
