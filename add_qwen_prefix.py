"""Put a few fixed words before every Qwen sentence, and add the Qwen runs under new names.

Run once from the repo root, after add_december_models.py and add_qwen_start_token.py:
    python add_qwen_prefix.py
Running it again changes nothing.

Why: language models put huge values on the first position(s) of a text. Qwen has no start token, so
those values could land on the concept word. <|endoftext|> fixed this for 0.5B, 1.5B and 7B but not
for 3B. With "Here is a sentence:" and a line break in front, all four sizes put the huge values in
those fixed words (1,760 to 11,847) and every word of the real sentence stays at 10 to 46.
We look for the concept only after the prefix.
"""
from pathlib import Path

TXT = Path("probing_norms/extract_features_text.py")
PREFIX = "Here is a sentence:\\n"  # as written in the Python source


def edit(src, old, new, what):
    n = src.count(old)
    assert n == 1, f"{what}: expected the original text once, found it {n} times"
    return src.replace(old, new, 1)


s = TXT.read_text()
if "-prefix-layers-" in s:
    print("already added")
else:
    assert "-start-layers-" in s, "run add_qwen_start_token.py first"
    # A prefix of any length: it must tokenize the same way in front of every sentence,
    # and the concept is searched for only after it.
    s = edit(s,
        '        def get_emb(sentence):\n'
        '            sentence = self.prefix + sentence\n'
        '            tokens_sentence = self.tokenizer.encode(sentence)\n'
        '            if self.prefix:  # the prefix must be one token at position 0\n'
        '                assert tokens_sentence[0] == self.tokenizer.convert_tokens_to_ids(self.prefix), tokens_sentence[:3]\n'
        '            result = self.find_location(tokens_variants, tokens_sentence)\n'
        '            if result is not None:\n'
        '                s, e = result["range"]\n',
        '        prefix_tokens = self.tokenizer.encode(self.prefix) if self.prefix else []\n'
        '        n_pre = len(prefix_tokens)\n'
        '\n'
        '        def get_emb(sentence):\n'
        '            sentence = self.prefix + sentence\n'
        '            tokens_sentence = self.tokenizer.encode(sentence)\n'
        '            # the prefix must stay the same tokens; look for the concept only after it\n'
        '            assert tokens_sentence[:n_pre] == prefix_tokens, tokens_sentence[: n_pre + 2]\n'
        '            result = self.find_location(tokens_variants, tokens_sentence[n_pre:])\n'
        '            if result is not None:\n'
        '                s, e = result["range"]\n'
        '                s, e = s + n_pre, e + n_pre\n',
        "prefix handling in get_emb")

    def qwen(size, a, b, context, tag):
        return (
            f'    "qwen2.5-{size.lower()}-contextual-{tag}-prefix-layers-{a}-to-{b}-seq-last": partial(\n'
            f'        HFModelContextual,\n'
            f'        model_type="qwen",\n'
            f'        model_id="Qwen/Qwen2.5-{size}",\n'
            f'        layer="layers-{a}-to-{b}",\n'
            f'        context_type="{context}",\n'
            f'        seq_pooling="last",\n'
            f'        dtype=torch.bfloat16,\n'
            f'        prefix="{PREFIX}",\n'
            f'    ),\n'
        )

    C50C, C50 = "gpt4o_50_constrained_concept_context_sentences_v2", "gpt4o_50_concept_context_sentences_v2"
    entries = (
        qwen("0.5B", 9, 16, C50C, "50c")
        + qwen("1.5B", 10, 18, C50C, "50c")
        + qwen("3B", 13, 24, C50C, "50c")
        + qwen("7B", 10, 18, C50C, "50c")
        + qwen("3B", 13, 24, C50, "50")
    )
    s = edit(s, '    "clap-text": CLAP,\n', entries + '    "clap-text": CLAP,\n', "registry")
    compile(s, str(TXT), "exec")
    TXT.write_text(s)
    print("added")
