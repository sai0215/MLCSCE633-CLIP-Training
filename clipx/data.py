"""Datasets and image/text preprocessing.

Expected layout under data_root (what the course archives extract to):
    clip_train/cc3m_train_subset.json
    clip_train/coco_val.json
    cc3m_subset_100k/cc_data/train/...
    mscoco_val/mscoco_val2014_subset_5k/*.jpg
    imagenet/val/<wnid>/*.JPEG
"""

import json
import os
import random
import re

from PIL import Image, ImageFile
from torch.utils.data import Dataset
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None

IMAGE_SIZE = 256
MAX_TOKENS = 30
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def clean_caption(caption, max_words=MAX_TOKENS):
    """Same normalisation as the course codebase."""
    caption = re.sub(r"([,.'!?\"()*#:;~])", "", caption.lower())
    caption = caption.replace("-", " ").replace("/", " ").replace("<person>", "person")
    caption = re.sub(r"\s{2,}", " ", caption).rstrip("\n").strip(" ")
    return " ".join(caption.split(" ")[:max_words])


def tokenize(tokenizer, texts):
    return tokenizer(list(texts), padding="max_length", truncation=True, max_length=MAX_TOKENS,
                     return_tensors="pt")


class RandAugmentLite:
    """Two random ops, each applied with probability 0.5, at the course code's magnitude 7/10.

    The constants below are that magnitude converted with the course code's formulas:
        brightness, sharpness   enhance factor 1.8 * 7/10 + 0.1 = 1.36
        shear                   0.3 * 7/10 = 0.21, i.e. about 12 degrees
        translate               10 px * 7/10 = 7 px
        rotate                  30 degrees * 7/10 = 21 degrees
    """

    OPS = ("identity", "autocontrast", "equalize", "brightness", "sharpness",
           "shear_x", "shear_y", "translate_x", "translate_y", "rotate")
    FILL = [128, 128, 128]

    def __init__(self, num_ops=2, prob=0.5):
        self.num_ops = num_ops
        self.prob = prob

    def _affine(self, img, angle=0.0, translate=(0, 0), shear=(0.0, 0.0)):
        return TF.affine(img, angle=angle, translate=list(translate), scale=1.0, shear=list(shear),
                         interpolation=InterpolationMode.BILINEAR, fill=self.FILL)

    def _apply(self, img, op):
        sign = random.choice((-1, 1))
        if op == "autocontrast":
            return TF.autocontrast(img)
        if op == "equalize":
            return TF.equalize(img)
        if op == "brightness":
            return TF.adjust_brightness(img, 1.36)
        if op == "sharpness":
            return TF.adjust_sharpness(img, 1.36)
        if op == "shear_x":
            return self._affine(img, shear=(sign * 12.0, 0.0))  # degrees, about 0.21 shear
        if op == "shear_y":
            return self._affine(img, shear=(0.0, sign * 12.0))
        if op == "translate_x":
            return self._affine(img, translate=(sign * 7, 0))
        if op == "translate_y":
            return self._affine(img, translate=(0, sign * 7))
        if op == "rotate":
            return self._affine(img, angle=sign * 21.0)
        return img

    def __call__(self, img):
        for op in random.choices(self.OPS, k=self.num_ops):
            if random.random() < self.prob:
                img = self._apply(img, op)
        return img


def train_transform(augment="randaug"):
    steps = [
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.5, 1.0), interpolation=InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(),
    ]
    if augment == "randaug":
        steps.append(RandAugmentLite())
    steps += [transforms.ToTensor(), transforms.Normalize(CLIP_MEAN, CLIP_STD)]
    return transforms.Compose(steps)


def retrieval_transform():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE), interpolation=InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(CLIP_MEAN, CLIP_STD),
    ])


def zeroshot_transform(norm="imagenet"):
    """The course code normalises ImageNet with ImageNet statistics, not CLIP's."""
    mean, std = (IMAGENET_MEAN, IMAGENET_STD) if norm == "imagenet" else (CLIP_MEAN, CLIP_STD)
    return transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


def _load_rgb(path):
    with Image.open(path) as img:
        return img.convert("RGB")


class CaptionTrainDataset(Dataset):
    def __init__(self, data_root, augment="randaug", limit=0,
                 ann_file="clip_train/cc3m_train_subset.json", image_dir="cc3m_subset_100k"):
        with open(os.path.join(data_root, ann_file)) as f:
            self.ann = json.load(f)
        if limit:
            self.ann = self.ann[:limit]
        self.image_root = os.path.join(data_root, image_dir)
        self.transform = train_transform(augment)

    def __len__(self):
        return len(self.ann)

    def __getitem__(self, index):
        item = self.ann[index]
        image = self.transform(_load_rgb(os.path.join(self.image_root, item["image"])))
        return image, clean_caption(item["caption"]), index


class RetrievalDataset(Dataset):
    """Images with several captions each. txt2img[t] is the image index of caption t."""

    def __init__(self, data_root, limit=0, ann_file="clip_train/coco_val.json",
                 image_dir="mscoco_val/mscoco_val2014_subset_5k"):
        with open(os.path.join(data_root, ann_file)) as f:
            ann = json.load(f)
        if limit:
            ann = ann[:limit]
        self.image_root = os.path.join(data_root, image_dir)
        self.images = [a["image"] for a in ann]
        self.texts, self.txt2img = [], []
        for image_index, a in enumerate(ann):
            for caption in a["caption"]:
                self.texts.append(clean_caption(caption))
                self.txt2img.append(image_index)
        self.transform = retrieval_transform()

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        return self.transform(_load_rgb(os.path.join(self.image_root, self.images[index])))


def zeroshot_dataset(data_root, norm="imagenet", image_dir="imagenet/val"):
    return datasets.ImageFolder(os.path.join(data_root, image_dir), transform=zeroshot_transform(norm))
