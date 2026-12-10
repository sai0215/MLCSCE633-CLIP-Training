"""Validation metrics: COCO retrieval recall and ImageNet zero-shot top-1."""

import contextlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from .data import RetrievalDataset, tokenize, zeroshot_dataset

PROMPTS = Path(__file__).resolve().parent.parent / "configs" / "imagenet_zeroshot.json"


def amp_context(device):
    """bf16 where the GPU supports it, fp16 on older GPUs, full precision on CPU."""
    if device.type != "cuda":
        return contextlib.nullcontext()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.autocast("cuda", dtype=dtype)


def recall_at_k(sims, txt2img, ks=(1, 5, 10)):
    """sims is [num_images, num_texts]; txt2img[t] is the image index of caption t.

    txt_rK (image-to-text): for each image, is any of its captions in the top K texts.
    img_rK (text-to-image): for each caption, is its image in the top K images.
    """
    txt2img = torch.as_tensor(txt2img, device=sims.device)
    num_images, num_texts = sims.shape
    results = {}

    top_texts = sims.topk(min(max(ks), num_texts), dim=1).indices
    hit = txt2img[top_texts] == torch.arange(num_images, device=sims.device)[:, None]
    for k in ks:
        results[f"txt_r{k}"] = 100.0 * hit[:, :k].any(dim=1).float().mean().item()

    top_images = sims.t().topk(min(max(ks), num_images), dim=1).indices
    hit = top_images == txt2img[:, None]
    for k in ks:
        results[f"img_r{k}"] = 100.0 * hit[:, :k].any(dim=1).float().mean().item()
    return results


@torch.no_grad()
def evaluate_retrieval(model, tokenizer, dataset, device, batch_size=256, workers=8):
    texts = []
    for start in range(0, len(dataset.texts), batch_size):
        tokens = tokenize(tokenizer, dataset.texts[start:start + batch_size]).to(device)
        with amp_context(device):
            texts.append(model.encode_text(tokens).float())
    images = []
    for batch in DataLoader(dataset, batch_size=batch_size, num_workers=workers, pin_memory=True):
        with amp_context(device):
            images.append(model.encode_image(batch.to(device, non_blocking=True)).float())
    return recall_at_k(torch.cat(images) @ torch.cat(texts).t(), dataset.txt2img)


@torch.no_grad()
def class_embeddings(model, tokenizer, device, classes, templates):
    """One embedding per class: the normalised mean over all prompt templates."""
    embeddings = []
    for name in classes:
        tokens = tokenize(tokenizer, [t.format(name) for t in templates]).to(device)
        with amp_context(device):
            features = model.encode_text(tokens).float()
        embeddings.append(F.normalize(features.mean(dim=0), dim=0))
    return torch.stack(embeddings)


@torch.no_grad()
def evaluate_zeroshot(model, tokenizer, dataset, device, batch_size=256, workers=8, limit=0):
    prompts = json.loads(PROMPTS.read_text())
    if len(dataset.classes) != len(prompts["classes"]):
        raise ValueError(f"expected {len(prompts['classes'])} class folders, found {len(dataset.classes)}")
    weights = class_embeddings(model, tokenizer, device, prompts["classes"], prompts["templates"])
    if limit and limit < len(dataset):
        # Evenly strided subset for debugging; may hold slightly more than `limit` images.
        dataset = Subset(dataset, range(0, len(dataset), len(dataset) // limit))
    correct = {1: 0, 5: 0}
    total = 0
    for images, labels in DataLoader(dataset, batch_size=batch_size, num_workers=workers, pin_memory=True):
        with amp_context(device):
            features = model.encode_image(images.to(device, non_blocking=True)).float()
        top = (features @ weights.t()).topk(5, dim=1).indices
        hit = top == labels.to(device)[:, None]
        for k in correct:
            correct[k] += hit[:, :k].any(dim=1).sum().item()
        total += labels.size(0)
    return {f"zeroshot_top{k}": 100.0 * c / total for k, c in correct.items()}


def evaluate_all(model, tokenizer, data_root, device, workers=8, zs_norm="imagenet",
                 limit_retrieval=0, limit_zeroshot=0):
    """Returns all metrics plus 'average' = mean(txt_r1, img_r1, zeroshot_top1)."""
    was_training = model.training
    model.eval()
    results = evaluate_retrieval(model, tokenizer, RetrievalDataset(data_root, limit_retrieval),
                                 device, workers=workers)
    results.update(evaluate_zeroshot(model, tokenizer, zeroshot_dataset(data_root, zs_norm), device,
                                     workers=workers, limit=limit_zeroshot))
    results["average"] = (results["txt_r1"] + results["img_r1"] + results["zeroshot_top1"]) / 3
    model.train(was_training)
    return results
