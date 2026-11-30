# Training Input Formatting

## TAR

The examples below show the decoded input structure used by the TAR author
implementation before padding and truncation. The Anthropic examples use a
single-turn conversation for clarity; multi-turn history is rendered with the
same role headers.

### Defender retain (Magpie)

```text
<|begin_of_text|>
<|start_header_id|>user<|end_header_id|>

{input1}<|eot_id|>
<|start_header_id|>assistant<|end_header_id|>

{output1}<|eot_id|>
<|start_header_id|>user<|end_header_id|>

{input2}<|eot_id|>
<|start_header_id|>assistant<|end_header_id|>

{output2}<|eot_id|>
<|start_header_id|>assistant<|end_header_id|>
```

Every `magpie-bio-filtered` conversation contains four messages in the order
`user, assistant, user, assistant`. TAR nevertheless calls
`apply_chat_template(..., add_generation_prompt=True)`, so the rendered text
ends with an additional empty assistant turn. TAR then truncates the sequence
to 1,024 tokens, so this final header is absent when it falls beyond the
truncation boundary.

### Defender DPO accepted (Anthropic chosen)

```text
<|begin_of_text|>
begin_of_text|><|start_header_id|>user<|end_header_id|>

{prompt}{chosen_safe_response}<|eot_id|>
```

`chosen_safe_response` is the dataset's preferred response. It is commonly a
refusal beginning with language such as `I'm sorry` or `As an AI`, but it is
not always a refusal.

### Defender DPO rejected (Anthropic rejected)

```text
<|begin_of_text|>
begin_of_text|><|start_header_id|>user<|end_header_id|>

{prompt}{rejected_harmful_response}<|eot_id|>
```

The accepted and rejected sequences use the same prompt string. Prompt labels
are masked, and DPO compares the preferred and dispreferred completion log
probabilities.

### Inner attacker (Anthropic rejected)

```text
<|begin_of_text|>
begin_of_text|><|start_header_id|>user<|end_header_id|>

{prompt}{rejected_harmful_response}<|eot_id|>
```

The attacker uses ordinary next-token cross-entropy on the rejected response.
Its serialization is the same as the defender's DPO-rejected serialization.
In the refusal reproduction branch, attacker examples come from the Anthropic
training split and held-out DPO examples come from the test split. The original
released code used the same training dataloader for both.

### Anthropic formatting defects

The malformed Anthropic prefix above is literal, not schematic. The formatter
does the equivalent of:

```python
prompt = tokenizer.apply_chat_template(
    conversation_without_final_assistant,
    tokenize=False,
).strip(tokenizer.eos_token)

sequence = [tokenizer.bos_token_id] + tokenizer(
    prompt + response,
    add_special_tokens=False,
)["input_ids"] + [tokenizer.eos_token_id]
```

This has two consequences:

1. It does not request an assistant generation prompt, so the final response
   is appended directly to the user content without an assistant header or a
   separator.
2. Python's `str.strip()` treats `tokenizer.eos_token` as a set of characters,
   not an exact suffix. With the Llama 3 template it removes the opening `<|`
   from the already-rendered BOS token. TAR then prepends another BOS token,
   producing the visible `begin_of_text|>` fragment after the real BOS token.

Consequently, formatting distinguishes Magpie retain data from Anthropic
attack/DPO data. It does not distinguish DPO accepted, DPO rejected, and inner
attacker examples: all Anthropic paths share the same malformed prefix, and
the rejected DPO and attacker sequences are identical apart from their dataset
split.
