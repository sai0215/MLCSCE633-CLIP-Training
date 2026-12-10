"""Add --freeze_bn and --freeze_stages to train.py (run after patch_ema.py).

    --freeze_bn           keep every BatchNorm of the image encoder in eval mode during
                          training: its running mean/variance stay the ImageNet ones; its
                          scale and shift still train
    --freeze_stages N     freeze ResNet stages entirely: 1 = the stem (conv1, bn1),
                          2 = stem + layer1, 3 = stem + layer1 + layer2. Their BatchNorms
                          are also kept in eval mode
"""

import sys
from pathlib import Path

path = Path(sys.argv[1] if len(sys.argv) > 1 else "train.py")
s = path.read_text()


def sub(old, new, count=1):
    global s
    n = s.count(old)
    if n != count:
        raise SystemExit(f"expected {count} match(es), found {n}: {old[:70]!r}")
    s = s.replace(old, new)


sub('ADDED_ARGS = {"cyclip_lambda": 0.0, "ema": 0.0, "ema_start_epoch": 0}',
    'ADDED_ARGS = {"cyclip_lambda": 0.0, "ema": 0.0, "ema_start_epoch": 0, "freeze_bn": False, "freeze_stages": 0}')

sub('    g.add_argument("--augment", choices=("randaug", "basic"), default="randaug")\n',
    '    g.add_argument("--augment", choices=("randaug", "basic"), default="randaug")\n'
    '    g.add_argument("--freeze_bn", action="store_true",\n'
    '                   help="keep the image encoder\'s BatchNorm layers in eval mode: running statistics stay "\n'
    '                        "the pretrained ImageNet ones (scale and shift still train)")\n'
    '    g.add_argument("--freeze_stages", type=int, default=0,\n'
    '                   help="freeze ResNet stages: 1 = stem, 2 = stem + layer1, "\n'
    '                        "3 = stem + layer1 + layer2")\n')

# Freeze parameters before the optimizer is built (param_groups skips requires_grad=False).
sub('    loss_fn = losses.build_loss(args, len(dataset)).to(device)\n',
    '    loss_fn = losses.build_loss(args, len(dataset)).to(device)\n'
    '    frozen_prefixes = ["visual_encoder.conv1.", "visual_encoder.bn1."] if args.freeze_stages >= 1 else []\n'
    '    frozen_prefixes += [f"visual_encoder.layer{k}." for k in range(1, args.freeze_stages)]\n'
    '    n_frozen = 0\n'
    '    for name, p in model.named_parameters():\n'
    '        if name.startswith(tuple(frozen_prefixes)):\n'
    '            p.requires_grad_(False)\n'
    '            n_frozen += p.numel()\n'
    '    bn_eval = [m for name, m in model.visual_encoder.named_modules()\n'
    '               if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)\n'
    '               and (args.freeze_bn or f"visual_encoder.{name}.".startswith(tuple(frozen_prefixes)))]\n'
    '    if args.freeze_bn or args.freeze_stages:\n'
    '        print(f"freeze: {n_frozen:,} parameters frozen ({frozen_prefixes or \'none\'}), "\n'
    '              f"{len(bn_eval)} BatchNorm layers kept in eval mode")\n')

# Re-apply after every model.train().
sub('        model.train()\n',
    '        model.train()\n'
    '        for m in bn_eval:\n'
    '            m.eval()\n')

path.write_text(s)
print("patched", path)
