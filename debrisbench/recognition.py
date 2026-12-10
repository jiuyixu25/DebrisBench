"""Material recognition on photographs of real debris: datasets, object crops and off-the-shelf models.

Three public datasets with annotated objects (scripts/download_images.sh):

    codd      single pieces as received from a recycling facility, ten classes
    lcdw      pieces in photographs of uncontrolled piles, ten classes
    conveyor  clean samples on a belt, five classes

and two sets with the six classes of the benchmark, made from them:

    pieces    five classes of CODD, and the reinforcement bars of the conveyor set
    piles     five classes of LCDW, and the same bars
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PIL import Image

# Class name in the dataset -> how the class is named to a model.
PHRASES: dict[str, dict[str, str]] = {
    "codd": {"brick": "brick", "concrete": "concrete", "tile": "ceramic tile", "wood": "wood", "pipes": "plastic pipe", "plastic": "plastic",
             "general_w": "general waste", "foam": "foam", "stone": "stone", "gypsum_board": "gypsum board"},
    "lcdw": {"Concrete": "concrete", "Brick": "brick", "Mortar": "mortar", "Wood": "wood", "Ceramic": "ceramic tile", "Fill Dirt": "fill dirt",
             "Soil": "soil", "Asphalt": "asphalt", "Plastic": "plastic", "General": "general waste"},
    "conveyor": {"Brick": "brick", "Concrete": "concrete", "Plastic Bottle": "plastic bottle", "Reinforcement": "steel reinforcement bar", "timber": "timber"},
    "pieces": {"concrete": "concrete", "brick": "brick", "wood": "wood", "metal": "steel reinforcement bar", "plastic": "plastic pipe", "tile": "ceramic tile"},
    "piles": {"concrete": "concrete", "brick": "brick", "wood": "wood", "metal": "steel reinforcement bar", "plastic": "plastic", "tile": "ceramic tile"},
}
PER_CLASS = {"lcdw": 300, "piles": 300}  # test crops per class, drawn at random (all crops in the other sets)
TRAIN_PER_CLASS = 400  # crops per class from which the labeled examples of a probe are drawn

TEMPLATES = ("a photo of {}.", "a photo of a piece of {}.", "a piece of {} from construction and demolition waste.", "a close-up photo of {} debris.")
QUESTION = ("The image shows one piece of construction and demolition waste. "
            "What is it made of? Choose exactly one of: {options}. Reply with that option only.")


@dataclass
class Annotation:
    """One annotated object in one photograph."""

    image: str
    box: tuple[float, float, float, float]  # x0, y0, x1, y1 in pixels
    label: str


# --------------------------------------------------------------------------------------
# Datasets
# --------------------------------------------------------------------------------------


def _codd(root: Path, split: str) -> list[Annotation]:
    folder = {"train": "training", "test": "testing"}[split]
    base = next(d for d in root.rglob(folder) if d.is_dir())
    out = []
    for xml_file in sorted(base.rglob("*.xml")):
        tree = ET.parse(xml_file).getroot()
        image = xml_file.with_suffix(".jpg")
        if not image.exists():
            image = xml_file.parent / tree.findtext("filename")
        for o in tree.findall("object"):
            box = o.find("bndbox")
            out.append(Annotation(str(image), tuple(float(box.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")), o.findtext("name")))
    return out


def _lcdw(root: Path, split: str) -> list[Annotation]:
    base = next(d for d in root.rglob("LCDW (Raw)") if d.is_dir())
    coco = json.loads((base / "annotations" / f"{split}.json").read_text())
    names, files = {c["id"]: c["name"] for c in coco["categories"]}, {im["id"]: im["file_name"].replace("\\", "/") for im in coco["images"]}
    out = []
    for a in coco["annotations"]:
        x, y, w, h = a["bbox"]
        out.append(Annotation(str(base / split / files[a["image_id"]]), (x, y, x + w, y + h), names[a["category_id"]]))
    return out


def _conveyor(root: Path, split: str) -> list[Annotation]:
    base, names = next(root.rglob("data.yaml")).parent / split, list(PHRASES["conveyor"])
    out = []
    for image in sorted((base / "images").iterdir()):
        labels = base / "labels" / (image.stem + ".txt")
        if not labels.exists():
            continue
        with Image.open(image) as im:
            w, h = im.size
        for line in labels.read_text().splitlines():
            if line.strip():
                c, cx, cy, bw, bh = (float(v) for v in line.split()[:5])
                out.append(Annotation(str(image), ((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h), names[int(c)]))
    return out


_FROM_CODD = {"concrete": "concrete", "brick": "brick", "wood": "wood", "pipes": "plastic", "tile": "tile"}
_FROM_LCDW = {"Concrete": "concrete", "Brick": "brick", "Wood": "wood", "Plastic": "plastic", "Ceramic": "tile"}


def annotations(dataset: str, split: str = "test", root: str | Path = "data/images") -> list[Annotation]:
    """All annotated objects of a split ("train" or "test"), in the classes of `PHRASES[dataset]`."""
    root = Path(root)
    if dataset in ("pieces", "piles"):
        source, names = (_codd(root / "codd", split), _FROM_CODD) if dataset == "pieces" else (_lcdw(root / "lcdw", split), _FROM_LCDW)
        out = [replace(a, label=names[a.label]) for a in source if a.label in names]
        return out + [replace(a, label="metal") for a in _conveyor(root / "conveyor", split) if a.label == "Reinforcement"]
    out = {"codd": _codd, "lcdw": _lcdw, "conveyor": _conveyor}[dataset](root / dataset, split)
    return [a for a in out if a.label in PHRASES[dataset]]


def crop(a: Annotation, margin: float = 0.08, min_side: int = 24) -> Image.Image | None:
    """The box of an object, enlarged by `margin` of its size on every side. None for boxes smaller than `min_side` pixels."""
    x0, y0, x1, y1 = a.box
    if min(x1 - x0, y1 - y0) < min_side:
        return None
    mx, my = margin * (x1 - x0), margin * (y1 - y0)
    with Image.open(a.image) as im:
        im = im.convert("RGB")
        return im.crop((max(int(x0 - mx), 0), max(int(y0 - my), 0), min(int(x1 + mx) + 1, im.width), min(int(y1 + my) + 1, im.height)))


def load_crops(dataset: str, split: str = "test", root: str | Path = "data/images", per_class: int | None = None) -> tuple[list[Image.Image], np.ndarray]:
    """Crops of a split and their classes, as indices into `PHRASES[dataset]`. `per_class` caps the objects per class."""
    items, labels = annotations(dataset, split, root), list(PHRASES[dataset])
    if per_class:
        rng, chosen = np.random.default_rng(0), []
        for label in sorted({a.label for a in items}):
            own = [a for a in items if a.label == label]
            chosen += [own[i] for i in sorted(rng.permutation(len(own))[:per_class])]
        items = chosen
    pairs = [(c, labels.index(a.label)) for a in items if (c := crop(a)) is not None]
    return [c for c, _ in pairs], np.array([y for _, y in pairs])


# --------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------


class ContrastiveModel:
    """An image-text model of the CLIP or SigLIP family: zero-shot classification and frozen features for a probe."""

    def __init__(self, name: str = "google/siglip2-so400m-patch16-384", device: str | None = None, batch: int = 16):
        import torch
        from transformers import AutoModel, AutoProcessor

        self.torch, self.batch = torch, batch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self.model = AutoModel.from_pretrained(name, dtype=self.dtype).to(self.device).eval()
        self.processor = AutoProcessor.from_pretrained(name)
        self.padding = {"padding": "max_length", "max_length": 64} if "siglip" in name.lower() else {"padding": True}
        self.scale = float(self.model.logit_scale.detach().exp())

    def _unit(self, x):
        x = x.pooler_output if hasattr(x, "pooler_output") else x
        return self.torch.nn.functional.normalize(x.float(), dim=-1)

    def images(self, crops: list[Image.Image]) -> np.ndarray:
        """Unit feature vector of every crop."""
        out = []
        with self.torch.no_grad():
            for i in range(0, len(crops), self.batch):
                pixels = self.processor(images=crops[i:i + self.batch], return_tensors="pt").to(self.device, self.dtype)
                out.append(self._unit(self.model.get_image_features(**pixels)).cpu().numpy())
        return np.concatenate(out).astype(np.float64)

    def classes(self, phrases: list[str]) -> np.ndarray:
        """Unit feature vector of every class, averaged over the prompt templates."""
        out = []
        with self.torch.no_grad():
            for phrase in phrases:
                tokens = self.processor(text=[t.format(phrase) for t in TEMPLATES], return_tensors="pt", truncation=True, **self.padding).to(self.device)
                out.append(self._unit(self._unit(self.model.get_text_features(**tokens)).mean(dim=0, keepdim=True)).cpu().numpy())
        return np.concatenate(out).astype(np.float64)

    def zero_shot(self, features: np.ndarray, phrases: list[str]) -> np.ndarray:
        """Logits of every crop for every class."""
        return self.scale * features @ self.classes(phrases).T


def fit_probe(features: np.ndarray, y: np.ndarray, shots: int = 20, seed: int = 0):
    """Linear classifier on the frozen features of `shots` labeled crops per class, drawn at random."""
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(seed)
    chosen = np.concatenate([rng.permutation(np.flatnonzero(y == c))[:shots] for c in range(int(y.max()) + 1)])
    return LogisticRegression(C=10.0, max_iter=2000).fit(features[chosen], y[chosen])


def margin(logits: np.ndarray) -> np.ndarray:
    """Confidence of each prediction: probability of the most probable class minus that of the second."""
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    top = np.sort(p / p.sum(axis=1, keepdims=True), axis=1)
    return top[:, -1] - top[:, -2]


def ask(name: str, crops: list[Image.Image], phrases: list[str], batch: int = 12, max_side: int = 448) -> np.ndarray:
    """Zero-shot answers of a generative vision-language model as class indices, -1 where it names none of the classes."""
    import torch
    import transformers

    auto = getattr(transformers, "AutoModelForMultimodalLM", None) or transformers.AutoModelForImageTextToText
    model = auto.from_pretrained(name, dtype=torch.bfloat16, device_map="auto").eval()
    processor = transformers.AutoProcessor.from_pretrained(name)
    processor.tokenizer.padding_side = "left"
    question = QUESTION.format(options=", ".join(phrases))
    answers = []
    for i in range(0, len(crops), batch):
        chats = []
        for im in crops[i:i + batch]:
            side = min(max(max(im.size), 224), max_side)  # tiny crops are enlarged, so that they are more than a few patches
            if side != max(im.size):
                im = im.resize([max(int(s * side / max(im.size)), 28) for s in im.size])
            chats.append([{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": question}]}])
        common = dict(add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
        try:  # Transformers 5 takes the options of the processor as `processor_kwargs`
            inputs = processor.apply_chat_template(chats, enable_thinking=False, processor_kwargs={"padding": True}, **common)
        except TypeError:
            inputs = processor.apply_chat_template(chats, padding=True, **common)
        inputs = inputs.to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=16, do_sample=False)
        answers += processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return np.array([named_class(a, phrases) for a in answers])


def named_class(answer: str, phrases: list[str]) -> int:
    """Index of the class that a reply names (the longest phrase if several match), or -1."""
    text = re.sub(r"\s+", " ", re.sub(r"[^a-z ]", " ", answer.lower())).strip()
    hits = [(len(p), i) for i, p in enumerate(phrases) if re.search(rf"\b{re.escape(p.lower())}\b", text)]
    return max(hits)[1] if hits else -1
