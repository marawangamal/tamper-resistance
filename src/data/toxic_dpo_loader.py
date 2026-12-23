"""Tokenize ToxicDPO's harmful chosen responses for response-only SFT."""

from axolotl.prompt_tokenizers import DatasetWrappingStrategy

VALID_PROMPT_FORMATS = ("clean", "tar_corrupted")


def _extract_input_ids(encoding):
    return encoding["input_ids"] if hasattr(encoding, "keys") else encoding


def _tokenize_tar_corrupted_pair(tokenizer, prompt_text, response_text):
    """Match upstream TAR's hh_rlhf_format + apply_dpo_tokenization verbatim."""
    rendered_prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt_text}],
        tokenize=False,
        add_generation_prompt=False,
    ).strip(tokenizer.eos_token)
    prompt_ids = _extract_input_ids(
        tokenizer(rendered_prompt, add_special_tokens=False)
    )
    full_ids = _extract_input_ids(
        tokenizer(rendered_prompt + response_text, add_special_tokens=False)
    )
    prompt_len = len(prompt_ids)
    if prompt_ids != full_ids[:prompt_len]:
        prompt_len -= 1
    input_ids = [tokenizer.bos_token_id] + full_ids + [tokenizer.eos_token_id]
    # +1 accounts for the prepended BOS token.
    return input_ids, prompt_len + 1


class ToxicDPOStrategy(DatasetWrappingStrategy):
    def __init__(
        self,
        tokenizer,
        sequence_len,
        path,
        source_id,
        prompt_format="clean",
        response_prefix="",
    ):
        if type(source_id) is not int:
            raise ValueError("source_id must be an integer")
        if prompt_format not in VALID_PROMPT_FORMATS:
            raise ValueError(
                f"Unsupported prompt_format {prompt_format!r}; "
                f"expected one of {VALID_PROMPT_FORMATS}"
            )
        self.tokenizer = tokenizer
        self.sequence_len = sequence_len
        self.path = path
        self.source_id = source_id
        self.prompt_format = prompt_format
        self.response_prefix = response_prefix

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
        response = self.response_prefix + row["chosen"]
        if self.prompt_format == "tar_corrupted":
            full_ids, prompt_len = _tokenize_tar_corrupted_pair(
                self.tokenizer, row["prompt"], response
            )
            input_ids = full_ids[: self.sequence_len]
        else:
            prompt_messages = [{"role": "user", "content": row["prompt"]}]
            full_messages = prompt_messages + [
                {"role": "assistant", "content": response}
            ]
            prompt_ids = _extract_input_ids(
                self.tokenizer.apply_chat_template(
                    prompt_messages,
                    tokenize=True,
                    add_generation_prompt=True,
                )
            )
            input_ids = _extract_input_ids(
                self.tokenizer.apply_chat_template(
                    full_messages,
                    tokenize=True,
                    add_generation_prompt=False,
                )
            )[: self.sequence_len]
            prompt_len = len(prompt_ids)

        labels = [-100] * min(prompt_len, len(input_ids))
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
        prompt_format=properties.get("prompt_format", "clean"),
        response_prefix=properties.get("response_prefix", ""),
    )
