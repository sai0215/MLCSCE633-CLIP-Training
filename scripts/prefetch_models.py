#!/usr/bin/env python
"""Download the two pretrained backbones into $HF_HOME so jobs can run offline."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from transformers import AutoTokenizer  # noqa: E402

from clipx.model import TEXT_ENCODER, DualEncoder  # noqa: E402

AutoTokenizer.from_pretrained(TEXT_ENCODER)
model = DualEncoder(pretrained=True)
print(f"cached weights; model has {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters")
