"""Shared inference and training definitions. No I/O on import."""

import re
from collections import Counter

import torch
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights

WEIGHTS = ResNet18_Weights.IMAGENET1K_V1
MODES = ("Image Only", "Text Only", "Image + Text", "Image + Text + Region")


def encoder(pretrained=True):
    net = resnet18(weights=WEIGHTS if pretrained else None)
    net.fc = nn.Identity()
    return net.eval().requires_grad_(False)


def tokens(text):
    return re.findall(r"[\w']+", text.lower())[:150]


def vocabulary(texts):
    counts = Counter(word for text in texts for word in tokens(text))
    return {word: i for i, (word, _) in enumerate(counts.most_common(19998), 2)}


def encode(text, vocab):
    ids = [vocab.get(t, 1) for t in tokens(text)] or [1]
    return ids + [0] * (150 - len(ids))


class Classifier(nn.Module):
    """A common sentiment head over cached vision features and/or review tokens."""

    def __init__(self, mode, vocab_size, regions, categories):
        super().__init__()
        self.mode = mode
        width = 0
        if mode != MODES[1]:
            self.visual = nn.Sequential(nn.Linear(512, 64), nn.LayerNorm(64), nn.ReLU())
            width += 64
        if mode != MODES[0]:
            self.embedding = nn.Embedding(vocab_size, 64, padding_idx=0)
            self.text_norm = nn.LayerNorm(64)
            width += 64
        if mode == MODES[3]:
            self.region = nn.Embedding(regions, 16, padding_idx=0)
            width += 16
        self.shared = nn.Sequential(nn.Linear(width, 64), nn.ReLU(), nn.Dropout(0.3))
        self.sentiment = nn.Linear(64, 1)
        if mode in MODES[2:]:
            self.category = nn.Linear(64, categories)
            self.rating = nn.Linear(64, 1)

    def forward(self, image, words, region):
        inputs = []
        weights = None
        if self.mode != MODES[1]:
            visual = self.visual(image)
            inputs.append(visual)
        if self.mode != MODES[0]:
            text = self.embedding(words)
            pooled = text.sum(1) / words.ne(0).sum(1, keepdim=True).clamp_min(1)
            if self.mode in MODES[2:]:
                scores = torch.bmm(text, visual.unsqueeze(2)).squeeze(2) / 8
                weights = scores.masked_fill(words == 0, -1e9).softmax(1)
                pooled = pooled + torch.bmm(weights.unsqueeze(1), text).squeeze(1)
            inputs.append(self.text_norm(pooled))
        if self.mode == MODES[3]:
            inputs.append(self.region(region))
        hidden = self.shared(torch.cat(inputs, 1))
        output = {"sentiment": self.sentiment(hidden).flatten()}
        if weights is not None:
            output.update(
                category=self.category(hidden),
                rating=self.rating(hidden).flatten().sigmoid(),
                attention=weights,
            )
        return output


def classifier(mode, mappings):
    return Classifier(
        mode,
        len(mappings["vocab"]) + 2,
        len(mappings["regions"]) + 1,
        len(mappings["categories"]) + 1,
    )
