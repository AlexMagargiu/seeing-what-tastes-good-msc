"""Add the two video models to the authors' image extractor.

Run once from the repo root:  python add_video_models.py   (running it again changes nothing)

  videomae-large-still   VideoMAE-L (MCG-NJU/videomae-large), 16 frames at 224 x 224
  vjepa2-large-still     V-JEPA 2-L (facebook/vjepa2-vitl-fpc64-256), 16 frames at 256 x 256

THINGS has only still images, so each image is repeated for all 16 frames. Each model's own resize,
crop and ImageNet normalization are used (VideoMAE: 224/224; V-JEPA 2: shortest edge 292, crop 256).
The vector is the mean of the last-layer tokens, like the paper's image ViTs. VideoMAE's position table
is fixed at 16 frames, so both models use 16. V-JEPA 2 runs its encoder only (no predictor).
"""
from pathlib import Path

IMG = Path("probing_norms/extract_features_image.py")


def edit(src, old, new, what):
    n = src.count(old)
    assert n == 1, f"{what}: expected the original text once, found it {n} times (run add_december_models.py first?)"
    return src.replace(old, new, 1)


s = IMG.read_text()
if '"videomae-large-still"' in s:
    print("already added")
else:
    s = edit(s, 'class DINOV3(nn.Module):\n',
        'class VideoStill(nn.Module):\n'
        '    """A video model given each image as a still clip (added by our team). Mean of the last-layer tokens."""\n'
        '\n'
        '    def __init__(self, kind, model_id, resize, crop, num_frames=16):\n'
        '        super(VideoStill, self).__init__()\n'
        '        if kind == "videomae":\n'
        '            from transformers import VideoMAEModel\n'
        '            self.model = VideoMAEModel.from_pretrained(model_id).eval()\n'
        '        elif kind == "vjepa2":\n'
        '            from transformers import VJEPA2Model\n'
        '            self.model = VJEPA2Model.from_pretrained(model_id).eval()\n'
        '        else:\n'
        '            raise ValueError(kind)\n'
        '        self.kind = kind\n'
        '        self.num_frames = num_frames\n'
        '        self.feature_dim = self.model.config.hidden_size\n'
        '        self.preprocess = T.Compose([\n'
        '            T.Resize(resize, interpolation=T.InterpolationMode.BILINEAR),\n'
        '            T.CenterCrop(crop),\n'
        '            T.ToTensor(),\n'
        '            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),\n'
        '        ])\n'
        '\n'
        '    def transform(self, x):\n'
        '        return self.preprocess(x.convert("RGB"))  # one frame (C, H, W)\n'
        '\n'
        '    def forward(self, x):\n'
        '        clip = x.unsqueeze(1).expand(-1, self.num_frames, -1, -1, -1).contiguous()  # (B, T, C, H, W)\n'
        '        if self.kind == "videomae":\n'
        '            tokens = self.model(pixel_values=clip).last_hidden_state\n'
        '        else:\n'
        '            tokens = self.model.get_vision_features(clip)  # encoder only\n'
        '        return tokens.mean(1)\n'
        '\n'
        '\n'
        'class DINOV3(nn.Module):\n',
        "VideoStill class")
    s = edit(s, '    # fmt: on\n}\n',
        '    # Added by our team (video models, each image as a still clip)\n'
        '    "videomae-large-still": partial(VideoStill, kind="videomae", model_id="MCG-NJU/videomae-large", resize=224, crop=224),\n'
        '    "vjepa2-large-still": partial(VideoStill, kind="vjepa2", model_id="facebook/vjepa2-vitl-fpc64-256", resize=292, crop=256),\n'
        '    # fmt: on\n}\n',
        "registry")
    compile(s, str(IMG), "exec")
    IMG.write_text(s)
    print("added")
