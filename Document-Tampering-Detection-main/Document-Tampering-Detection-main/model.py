"""
Stage B - Tampering localization model (replaces Grad-CAM).

A U-Net with a ResNet encoder. This is deliberately built so you can load the
weights of your existing trained ResNet classifier as the encoder, then train
only (or mostly) the decoder to produce a per-pixel tampering mask.

Output: a single-channel logit map at input resolution. Apply sigmoid for
per-pixel tampering probability.
"""

import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from forensics import stack_num_channels


def _adapt_first_conv(conv: nn.Conv2d, in_channels: int) -> nn.Conv2d:
    """Replace a 3-channel stem conv with an `in_channels` one.

    The original RGB weights are copied into the first 3 channels; extra
    forensic channels are initialized from the mean of the RGB weights so the
    network starts from a sensible point. That mean is divided by the number of
    extra channels: the pretrained BatchNorm downstream expects the activation
    magnitude produced by 3 input channels, so spreading one RGB-mean's worth
    of weight across the N forensic channels (rather than giving each the full
    mean) keeps the first-layer output near the regime those running stats were
    fit to, instead of inflating it ~(1 + N/3)x on the first steps.
    """
    if in_channels == 3:
        return conv
    new = nn.Conv2d(in_channels, conv.out_channels,
                    kernel_size=conv.kernel_size, stride=conv.stride,
                    padding=conv.padding, bias=conv.bias is not None)
    with torch.no_grad():
        w = conv.weight  # (out, 3, k, k)
        new.weight[:, :3] = w
        if in_channels > 3:
            n_extra = in_channels - 3
            mean_w = w.mean(dim=1, keepdim=True) / n_extra
            new.weight[:, 3:] = mean_w.repeat(1, n_extra, 1, 1)
    return new


class _DecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )

    def forward(self, x, skip):
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        if skip is not None:
            # pad if odd sizes cause a 1px mismatch
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear",
                                  align_corners=False)
            x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class ResNetUNet(nn.Module):
    """ResNet-encoder U-Net for binary tampering segmentation.

    Args:
        in_channels: number of input channels (7 for RGB+ELA+SRM, 3 for RGB).
        backbone: 'resnet18', 'resnet34', or 'resnet50'.
        pretrained: load ImageNet weights for the encoder.
    """

    def __init__(self, in_channels: int = 7, backbone: str = "resnet34",
                 pretrained: bool = True):
        super().__init__()
        weights = "DEFAULT" if pretrained else None
        net = getattr(torchvision.models, backbone)(weights=weights)

        net.conv1 = _adapt_first_conv(net.conv1, in_channels)

        # Encoder stages
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu)  # /2, C=64
        self.pool = net.maxpool                                  # /4
        self.layer1 = net.layer1                                 # /4
        self.layer2 = net.layer2                                 # /8
        self.layer3 = net.layer3                                 # /16
        self.layer4 = net.layer4                                 # /32

        # Channel widths differ between resnet18/34 and resnet50.
        if backbone in ("resnet18", "resnet34"):
            c1, c2, c3, c4, c5 = 64, 64, 128, 256, 512
        else:  # resnet50/101/152 use bottleneck expansion
            c1, c2, c3, c4, c5 = 64, 256, 512, 1024, 2048

        self.dec4 = _DecoderBlock(c5, c4, 256)
        self.dec3 = _DecoderBlock(256, c3, 128)
        self.dec2 = _DecoderBlock(128, c2, 64)
        self.dec1 = _DecoderBlock(64, c1, 32)
        self.dec0 = _DecoderBlock(32, 0, 16)   # final upsample to full res
        self.head = nn.Conv2d(16, 1, kernel_size=1)

    def forward(self, x):
        s0 = self.stem(x)      # /2   c1
        p = self.pool(s0)      # /4
        s1 = self.layer1(p)    # /4   c2
        s2 = self.layer2(s1)   # /8   c3
        s3 = self.layer3(s2)   # /16  c4
        s4 = self.layer4(s3)   # /32  c5

        d = self.dec4(s4, s3)  # /16
        d = self.dec3(d, s2)   # /8
        d = self.dec2(d, s1)   # /4
        d = self.dec1(d, s0)   # /2
        d = self.dec0(d, None)  # /1
        return self.head(d)    # (B, 1, H, W) logits


# torchvision classifiers name the stem "conv1"/"bn1"; this model wraps the
# same modules in nn.Sequential as "stem.0"/"stem.1".
_STEM_REMAP = {"conv1": "stem.0", "bn1": "stem.1"}
_ENCODER_PREFIXES = ("stem.", "layer1.", "layer2.", "layer3.", "layer4.")


def load_classifier_encoder(model: ResNetUNet, state_dict: dict) -> None:
    """Load weights from an existing ResNet classifier into the encoder.

    conv1/bn1 are remapped to their stem.* names; shape-incompatible keys
    (the adapted first conv when in_channels != 3) and non-encoder keys (the
    fc head) are skipped. Use this to reuse your trained model.
    """
    own = model.state_dict()
    loaded = 0
    for k, v in state_dict.items():
        # strip common prefixes from a torchvision classifier checkpoint
        name = k.replace("module.", "")
        head, dot, rest = name.partition(".")
        if head in _STEM_REMAP:
            name = _STEM_REMAP[head] + dot + rest
        if not name.startswith(_ENCODER_PREFIXES):
            continue
        if name in own and own[name].shape == v.shape:
            own[name] = v
            loaded += 1
    model.load_state_dict(own)
    print(f"loaded {loaded} encoder tensors from classifier checkpoint")


# Hard defaults for the Stage-C token pipeline. A checkpoint may carry a
# "profile" dict overriding any of these (per-model tuned values, e.g.
# tamper_seg_real.pth wants style_check=False, min_frac_hot=0.30 - numbers
# that used to live only in the README and were silently wrong to run any
# other model with). Explicit CLI values override the profile in turn.
PROFILE_DEFAULTS = {
    "token_thresh": 0.30,
    "pixel_thresh": 0.50,
    "min_frac_hot": 0.10,
    "combined_thresh": 1.5,
    "style_check": True,
    "width_ths": 0.2,
    "char_split": True,
    # detector-fusion settings travel with the checkpoint too, so tuning them
    # via evaluate.py doesn't leave the values living only in the README (the
    # exact drift the profile mechanism exists to prevent). Absent from older
    # profiles -> resolve_profile fills these defaults, so behavior is unchanged.
    "det_thresh": 0.5,
    "det_overlap": 0.30,
}


def resolve_profile(profile, **cli):
    """Merge threshold settings: hard defaults < checkpoint profile < CLI.

    `cli` values of None mean "not given on the command line". Returns a dict
    with every PROFILE_DEFAULTS key filled. Unknown profile keys are ignored
    so an old script can load a newer checkpoint.
    """
    out = dict(PROFILE_DEFAULTS)
    if profile:
        out.update({k: v for k, v in profile.items() if k in out})
    out.update({k: v for k, v in cli.items() if k in out and v is not None})
    return out


def save_profile_to_checkpoint(weights_path: str, profile: dict):
    """Embed a tuned inference profile into an existing checkpoint file.

    Legacy raw-state-dict checkpoints are wrapped into the metadata-dict
    format ({"state_dict": ...}); they keep needing --backbone/--no_rgb flags
    (those keys stay absent) but gain the profile.
    """
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
    if not (isinstance(ckpt, dict) and "state_dict" in ckpt):
        ckpt = {"state_dict": ckpt}
    ckpt["profile"] = {k: profile[k] for k in PROFILE_DEFAULTS if k in profile}
    tmp = weights_path + ".tmp"
    torch.save(ckpt, tmp)
    os.replace(tmp, weights_path)


def read_profile(weights_path: str, map_location="cpu"):
    """Read just the tuned threshold profile from a checkpoint.

    Returns the profile dict, or None for legacy raw state_dicts and
    checkpoints saved before profiles existed. evaluate.py uses this to resolve
    thresholds before its expensive collect pass without building the model and
    copying ~100 MB of weights it then throws away (load_model does both).
    """
    ckpt = torch.load(weights_path, map_location=map_location, weights_only=True)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        return ckpt.get("profile")
    return None


def load_model(weights_path: str, map_location="cpu",
               backbone: str = "resnet34", in_channels: int = 7):
    """Build a ResNetUNet from a train.py checkpoint.

    Accepts both formats:
      * metadata dict {"state_dict", "backbone", "in_channels", "include_rgb"}
        (what train.py writes now) - backbone/in_channels come from the file,
        so the caller no longer has to re-supply matching flags;
      * legacy raw state_dict (e.g. tamper_seg_v3.pth) - falls back to the
        `backbone` / `in_channels` arguments.

    Returns (model, include_rgb, profile, srm_norm); include_rgb is None for
    legacy checkpoints (caller decides, e.g. from a --no_rgb flag), profile is
    the checkpoint's tuned threshold dict or None (see resolve_profile), and
    srm_norm is the SRM normalization the model was trained with
    ("per_image" for checkpoints from before it was stored). The model is in
    eval mode on CPU/`map_location` - call .to(device) yourself.
    """
    ckpt = torch.load(weights_path, map_location=map_location, weights_only=True)
    include_rgb = None
    profile = None
    srm_norm = "per_image"
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        backbone = ckpt.get("backbone", backbone)
        in_channels = ckpt.get("in_channels", in_channels)
        include_rgb = ckpt.get("include_rgb")
        profile = ckpt.get("profile")
        srm_norm = ckpt.get("srm_norm", "per_image")
        state_dict = ckpt["state_dict"]
    else:
        state_dict = ckpt
    model = ResNetUNet(in_channels=in_channels, backbone=backbone, pretrained=False)
    model.load_state_dict(state_dict)
    model.eval()
    return model, include_rgb, profile, srm_norm


def load_inference_model(weights_path: str, backbone: str = "resnet34",
                         include_rgb: bool = True, device: str = None):
    """Load a checkpoint ready for inference and reconcile its channel config.

    Wraps load_model with the two steps infer.py and evaluate.py both need:
    pick a device (CUDA if available unless one is given), build the model with
    the right in_channels for `include_rgb`, and let a checkpoint's own stored
    include_rgb override the caller's flag (new checkpoints carry it; legacy raw
    state_dicts return None and leave the flag as-is). Keeps that override in one
    place so the two entry points can't drift.

    Returns (model_on_device, include_rgb, device, profile, srm_norm) -
    profile is the checkpoint's tuned threshold dict or None (feed it to
    resolve_profile); srm_norm must be passed to the forensic-stack build so
    inference matches training (run_localizer takes it).
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt_include_rgb, profile, srm_norm = load_model(
        weights_path, map_location=device, backbone=backbone,
        in_channels=stack_num_channels(include_rgb))
    if ckpt_include_rgb is not None:
        include_rgb = ckpt_include_rgb
    model.to(device)
    return model, include_rgb, device, profile, srm_norm


if __name__ == "__main__":
    m = ResNetUNet(in_channels=7, backbone="resnet34", pretrained=False)
    x = torch.randn(2, 7, 256, 256)
    y = m(x)
    print("input", tuple(x.shape), "-> output", tuple(y.shape))
    assert y.shape == (2, 1, 256, 256)

    # load_classifier_encoder: a torchvision-style classifier checkpoint must
    # land its bn1/layer* weights in the encoder (conv1 is skipped only
    # because the 7-channel adapted stem conv has a different shape).
    clf = torchvision.models.resnet34(weights=None)
    m2 = ResNetUNet(in_channels=7, backbone="resnet34", pretrained=False)
    load_classifier_encoder(m2, clf.state_dict())
    assert torch.equal(m2.stem[1].weight, clf.bn1.weight), "bn1 -> stem.1 remap failed"
    assert torch.equal(m2.layer4[0].conv1.weight, clf.layer4[0].conv1.weight)

    # profile round-trip: embed into a checkpoint, read back via load_model,
    # and resolve with the defaults < profile < CLI precedence.
    import os
    import tempfile
    small = ResNetUNet(in_channels=4, backbone="resnet18", pretrained=False)
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "ck.pth")
        torch.save({"state_dict": small.state_dict(), "backbone": "resnet18",
                    "in_channels": 4, "include_rgb": False,
                    "srm_norm": "fixed"}, p)
        save_profile_to_checkpoint(p, {"min_frac_hot": 0.30,
                                       "style_check": False,
                                       "bogus_key": 1})
        _, inc, prof, srm = load_model(p)
        assert inc is False and prof == {"min_frac_hot": 0.30, "style_check": False}
        assert srm == "fixed", "srm_norm must round-trip through the checkpoint"
        # read_profile must return the same profile without building the model
        assert read_profile(p) == {"min_frac_hot": 0.30, "style_check": False}
        r = resolve_profile(prof, min_frac_hot=None, combined_thresh=2.0)
        assert r["min_frac_hot"] == 0.30      # from profile
        assert r["style_check"] is False      # from profile
        assert r["combined_thresh"] == 2.0    # CLI overrides
        assert r["token_thresh"] == 0.30      # hard default

        # legacy raw state_dict: embedding must wrap it, and it must stay loadable
        p2 = os.path.join(td, "legacy.pth")
        torch.save(small.state_dict(), p2)
        save_profile_to_checkpoint(p2, {"combined_thresh": 1.0})
        _, inc2, prof2, srm2 = load_model(p2, backbone="resnet18", in_channels=4)
        assert inc2 is None and prof2 == {"combined_thresh": 1.0}
        assert srm2 == "per_image", "checkpoints without srm_norm default to per_image"
    print("profile round-trip OK")
    print("OK")
