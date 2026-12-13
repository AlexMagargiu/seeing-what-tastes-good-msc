"""Give Qwen a start token, like Gemma has, and add the five Qwen runs again under new names.

Run once from the repo root, after add_december_models.py:  python add_qwen_start_token.py
Running it again changes nothing.

Why: Qwen's tokenizer adds no start token, so the first token of each sentence gets the huge values
that language models put on the first position. When the concept word opens a sentence, we read that
vector instead of the word's meaning. We put Qwen's <|endoftext|> token (its document separator)
in front of every sentence, so the first position is never the concept. Gemma's tokenizer already
adds its own start token, so the paper's models do not change.
"""
from pathlib import Path

TXT = Path("probing_norms/extract_features_text.py")


def edit(src, old, new, what):
    n = src.count(old)
    assert n == 1, f"{what}: expected the original text once, found it {n} times (run add_december_models.py first?)"
    return src.replace(old, new, 1)


s = TXT.read_text()
if "-start-layers-" in s:
    print("already added")
else:
    s = edit(s,
        '    def __init__(self, model_type, model_id, layer, context_type, seq_pooling="mean", dtype=None):\n'
        '        super().__init__(model_type, model_id, layer, seq_pooling, dtype=dtype)\n',
        '    def __init__(self, model_type, model_id, layer, context_type, seq_pooling="mean", dtype=None, prefix=""):\n'
        '        super().__init__(model_type, model_id, layer, seq_pooling, dtype=dtype)\n'
        '        self.prefix = prefix  # text put in front of every sentence, e.g. a start token\n',
        "HFModelContextual prefix")
    s = edit(s,
        '        def get_emb(sentence):\n'
        '            tokens_sentence = self.tokenizer.encode(sentence)\n',
        '        def get_emb(sentence):\n'
        '            sentence = self.prefix + sentence\n'
        '            tokens_sentence = self.tokenizer.encode(sentence)\n'
        '            if self.prefix:  # the prefix must be one token at position 0\n'
        '                assert tokens_sentence[0] == self.tokenizer.convert_tokens_to_ids(self.prefix), tokens_sentence[:3]\n',
        "prefix in get_emb")

    def qwen(size, a, b, context, tag):
        return (
            f'    "qwen2.5-{size.lower()}-contextual-{tag}-start-layers-{a}-to-{b}-seq-last": partial(\n'
            f'        HFModelContextual,\n'
            f'        model_type="qwen",\n'
            f'        model_id="Qwen/Qwen2.5-{size}",\n'
            f'        layer="layers-{a}-to-{b}",\n'
            f'        context_type="{context}",\n'
            f'        seq_pooling="last",\n'
            f'        dtype=torch.bfloat16,\n'
            f'        prefix="<|endoftext|>",\n'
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
