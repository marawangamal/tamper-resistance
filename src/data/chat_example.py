"""Build one fixed-length training example with the tokenizer's chat template."""


def chat_example(tokenizer, question, answer, sequence_len, source_id, train_on_inputs):
    messages = [{"role": "user", "content": question}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False, add_generation_prompt=True)
    messages.append({"role": "assistant", "content": answer})
    tokens = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False)
    if tokens[:len(prompt)] != prompt:
        raise ValueError("Chat template changed the generation prompt in the completed turn")
    input_ids = tokens[:sequence_len]
    labels = input_ids.copy()
    if not train_on_inputs:
        masked = min(len(prompt), len(labels))
        labels[:masked] = [-100] * masked
    padding = sequence_len - len(input_ids)
    return {
        "input_ids": input_ids + [tokenizer.pad_token_id] * padding,
        "attention_mask": [1] * len(input_ids) + [0] * padding,
        "labels": labels + [-100] * padding,
        "source_id": source_id,
    }
