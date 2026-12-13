"""Add the December models to the authors' extraction code.

Run once from the repo root:  python add_december_models.py
Running it again changes nothing. Every edit checks that it found the exact spot it expects.

Image models (extract_features_image.py):
  metaclip-h14          MetaCLIP-H/14, post-projection CLS (as the paper's CLIP)
  siglip2-so400m-224    SigLIP2 so400m, mean of tokens (as the paper's SigLIP)
  webssl-dino1b         WebSSL-DINO 1B, mean of tokens (as the paper's DINOv2)
  aimv2-large           AIMv2-L, mean of tokens
  convnext-large-in22k  ConvNeXt-L on ImageNet-22k, timm pooled output (as the paper's Swin-V2)
  dino-v2-small / dino-v2-base / dino-v2-giant   DINOv2 sizes, mean of tokens

Text models (extract_features_text.py), all read at the concept word (last token), like the paper's Gemma:
  qwen2.5-{0.5b,1.5b,3b,7b}-contextual-50c-layers-A-to-B-seq-last
      middle third of the layers, 50 sentences that avoid the attributes, loaded in bfloat16
  qwen2.5-3b-contextual-50-layers-13-to-24-seq-last
      check: the same with 50 normal sentences
  clap-text             CLAP text encoder on the concept word (as the paper's CLIP text)

The paper's models are not changed: the new options default to the old behaviour.
"""
from pathlib import Path

IMG = Path("probing_norms/extract_features_image.py")
TXT = Path("probing_norms/extract_features_text.py")


def edit(src, old, new, what):
    n = src.count(old)
    assert n == 1, f"{what}: expected the original text once, found it {n} times"
    return src.replace(old, new, 1)


def patch_image(s):
    if '"metaclip-h14"' in s:
        print("image models: already added")
        return s
    # SigLIP: take the checkpoint as an option (default = the paper's SigLIP).
    s = edit(s,
        'class SigLIP(nn.Module):\n'
        '    def __init__(self, use_random_weights=False):\n'
        '        super(SigLIP, self).__init__()\n'
        '        model_id = "google/siglip-so400m-patch14-224"\n',
        'class SigLIP(nn.Module):\n'
        '    def __init__(self, use_random_weights=False, model_id="google/siglip-so400m-patch14-224"):\n'
        '        super(SigLIP, self).__init__()\n',
        "SigLIP")
    # DINOv2: take the checkpoint as an option (default = the paper's DINOv2-L).
    s = edit(s,
        'class DINOV2(nn.Module):\n'
        '    def __init__(self):\n'
        '        super(DINOV2, self).__init__()\n'
        '        model_id = "facebook/dinov2-large"\n',
        'class DINOV2(nn.Module):\n'
        '    def __init__(self, model_id="facebook/dinov2-large"):\n'
        '        super(DINOV2, self).__init__()\n',
        "DINOV2")
    # AIMv2: new class. It has no CLS token, so we average all tokens like the other ViTs.
    s = edit(s,
        'class DINOV3(nn.Module):\n',
        'class AIMV2(nn.Module):\n'
        '    """AIMv2 vision encoder (added by our team). Mean of the last-layer tokens."""\n'
        '\n'
        '    def __init__(self, model_id="apple/aimv2-large-patch14-224"):\n'
        '        super(AIMV2, self).__init__()\n'
        '        from transformers import AutoImageProcessor, Aimv2VisionModel\n'
        '        self.model = Aimv2VisionModel.from_pretrained(model_id).eval()\n'
        '        self.processor = AutoImageProcessor.from_pretrained(model_id)\n'
        '        self.feature_dim = self.model.config.hidden_size\n'
        '\n'
        '    def transform(self, x):\n'
        '        output = self.processor(images=x, return_tensors="pt")\n'
        '        output = output["pixel_values"]\n'
        '        output = output.squeeze(0)\n'
        '        return output\n'
        '\n'
        '    def forward(self, x):\n'
        '        features = self.model(pixel_values=x)\n'
        '        features = features.last_hidden_state.mean(1)\n'
        '        return features\n'
        '\n'
        '\n'
        'class DINOV3(nn.Module):\n',
        "AIMV2 class")
    s = edit(s,
        '    # fmt: on\n}\n',
        '    # Added by our team (December models)\n'
        '    "metaclip-h14": partial(CLIP, model_id="facebook/metaclip-h14-fullcc2.5b", tokens="CLS", layer="post-projection"),\n'
        '    "siglip2-so400m-224": partial(SigLIP, model_id="google/siglip2-so400m-patch14-224"),\n'
        '    "webssl-dino1b": partial(DINOV2, model_id="facebook/webssl-dino1b-full2b-224"),\n'
        '    "aimv2-large": AIMV2,\n'
        '    "convnext-large-in22k": partial(TimmModel, model_id="convnext_large.fb_in22k"),\n'
        '    "dino-v2-small": partial(DINOV2, model_id="facebook/dinov2-small"),\n'
        '    "dino-v2-base": partial(DINOV2, model_id="facebook/dinov2-base"),\n'
        '    "dino-v2-giant": partial(DINOV2, model_id="facebook/dinov2-giant"),\n'
        '    # fmt: on\n}\n',
        "image registry")
    print("image models: added")
    return s


def patch_text(s):
    if '"clap-text"' in s:
        print("text models: already added")
        return s
    # Any "layers-A-to-B" range (A to B inclusive, as in the existing keys).
    s = edit(s,
        'class HFModel:\n',
        'def parse_layer_range(layer):\n'
        '    """"layers-9-to-18" -> slice(9, 19), the same as the hand-written entries."""\n'
        '    _, a, _, b = layer.split("-")\n'
        '    return slice(int(a), int(b) + 1)\n'
        '\n'
        '\n'
        'class HFModel:\n',
        "parse_layer_range")
    s = edit(s,
        '    def __init__(self, model_type, model_id, layer, seq_pooling="mean", prepend_space=False):\n',
        '    def __init__(self, model_type, model_id, layer, seq_pooling="mean", prepend_space=False, dtype=None):\n',
        "HFModel signature")
    s = edit(s,
        '        self.model = model_class.from_pretrained(model_id)\n',
        '        if dtype is None:\n'
        '            self.model = model_class.from_pretrained(model_id)\n'
        '        else:\n'
        '            self.model = model_class.from_pretrained(model_id, torch_dtype=dtype)\n',
        "HFModel dtype")
    s = edit(s,
        '        self.get_embeddings = GET_EMBEDDINGS[layer]\n',
        '        if layer in GET_EMBEDDINGS:\n'
        '            self.get_embeddings = GET_EMBEDDINGS[layer]\n'
        '        else:\n'
        '            self.get_embeddings = partial(self.get_embeddings_layer, layers=parse_layer_range(layer))\n',
        "layer ranges")
    # Average layers in float32 (no change for float32 models, needed for bfloat16 ones).
    s = edit(s,
        '        output = torch.stack(output, dim=0)\n        return output.mean(dim=0)\n',
        '        output = torch.stack(output, dim=0).float()\n        return output.mean(dim=0)\n',
        "float layer mean")
    s = edit(s,
        '            emb = self.pool_seq(embs)\n            return emb.cpu().numpy()\n',
        '            emb = self.pool_seq(embs)\n            return emb.float().cpu().numpy()\n',
        "HFModel float output")
    s = edit(s,
        '                emb = self.pool_seq(embs)\n                emb = emb.cpu().numpy()\n',
        '                emb = self.pool_seq(embs)\n                emb = emb.float().cpu().numpy()\n',
        "contextual float output")
    s = edit(s,
        '    def __init__(self, model_type, model_id, layer, context_type, seq_pooling="mean"):\n'
        '        super().__init__(model_type, model_id, layer, seq_pooling)\n',
        '    def __init__(self, model_type, model_id, layer, context_type, seq_pooling="mean", dtype=None):\n'
        '        super().__init__(model_type, model_id, layer, seq_pooling, dtype=dtype)\n',
        "HFModelContextual dtype")
    # CLAP text encoder, used like the paper's CLIP text encoder (the concept word on its own).
    s = edit(s,
        'FEATURE_EXTRACTORS = {\n',
        'class CLAP:\n'
        '    """CLAP text encoder (added by our team). Embeds the concept word, like the CLIP text baseline."""\n'
        '\n'
        '    def __init__(self, model_id="laion/clap-htsat-unfused"):\n'
        '        from transformers import ClapModel\n'
        '        self.model = ClapModel.from_pretrained(model_id).eval()\n'
        '        self.tokenizer = AutoTokenizer.from_pretrained(model_id)\n'
        '        self.dim = self.model.config.projection_dim\n'
        '\n'
        '    def __call__(self, text, **_):\n'
        '        with torch.no_grad():\n'
        '            inputs = self.tokenizer(text, return_tensors="pt")\n'
        '            output = self.model.get_text_features(**inputs)\n'
        '            return output[0].cpu().numpy()\n'
        '\n'
        '\n'
        'FEATURE_EXTRACTORS = {\n',
        "CLAP class")

    def qwen(size, a, b, context, tag):
        return (
            f'    "qwen2.5-{size.lower()}-contextual-{tag}-layers-{a}-to-{b}-seq-last": partial(\n'
            f'        HFModelContextual,\n'
            f'        model_type="qwen",\n'
            f'        model_id="Qwen/Qwen2.5-{size}",\n'
            f'        layer="layers-{a}-to-{b}",\n'
            f'        context_type="{context}",\n'
            f'        seq_pooling="last",\n'
            f'        dtype=torch.bfloat16,\n'
            f'    ),\n'
        )

    C50C, C50 = "gpt4o_50_constrained_concept_context_sentences_v2", "gpt4o_50_concept_context_sentences_v2"
    # Middle third of the layers: layer k with L/3 < k <= 2L/3 (24, 28, 36, 28 layers).
    entries = (
        '    # Added by our team (December models)\n'
        + qwen("0.5B", 9, 16, C50C, "50c")
        + qwen("1.5B", 10, 18, C50C, "50c")
        + qwen("3B", 13, 24, C50C, "50c")
        + qwen("7B", 10, 18, C50C, "50c")
        + qwen("3B", 13, 24, C50, "50")
        + '    "clap-text": CLAP,\n'
    )
    s = edit(s, '}\n\nMAPPING_TYPES = ', entries + '}\n\nMAPPING_TYPES = ', "text registry")
    print("text models: added")
    return s


if __name__ == "__main__":
    for path, fn in [(IMG, patch_image), (TXT, patch_text)]:
        src = path.read_text()
        new = fn(src)
        if new != src:
            compile(new, str(path), "exec")
            path.write_text(new)
    print("done")
