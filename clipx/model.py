"""Dual encoder fixed by the project rules: ResNet-50 (timm) + DistilBERT.

Submodule names (visual_encoder, vision_proj, text_encoder, text_proj) and the
linear projection heads match the course codebase, so a saved checkpoint loads
into the course evaluation script. Do not rename them or change the heads
without confirming how your submitted model will be loaded.
"""

import timm
import torch.nn.functional as F
from torch import nn
from transformers import AutoConfig, AutoModel

IMAGE_ENCODER = "resnet50"
TEXT_ENCODER = "distilbert-base-uncased"


class DualEncoder(nn.Module):
    def __init__(self, embed_dim=256, pretrained=True):
        """pretrained=False builds the architecture only (for loading a checkpoint)."""
        super().__init__()
        self.visual_encoder = timm.create_model(IMAGE_ENCODER, pretrained=pretrained, num_classes=0)
        if pretrained:
            self.text_encoder = AutoModel.from_pretrained(TEXT_ENCODER)
        else:
            self.text_encoder = AutoModel.from_config(AutoConfig.from_pretrained(TEXT_ENCODER))
        self.vision_proj = nn.Linear(self.visual_encoder.num_features, embed_dim)
        self.text_proj = nn.Linear(self.text_encoder.config.hidden_size, embed_dim)

    def encode_image(self, images):
        return F.normalize(self.vision_proj(self.visual_encoder(images)), dim=-1)

    def encode_text(self, tokens):
        out = self.text_encoder(input_ids=tokens["input_ids"], attention_mask=tokens["attention_mask"])
        return F.normalize(self.text_proj(out.last_hidden_state[:, 0]), dim=-1)

    def forward(self, images, tokens):
        return self.encode_image(images), self.encode_text(tokens)
