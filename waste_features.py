"""
waste_features.py
=================
Shared code for the Waste Classification project (AIC354).

THIS ONE FILE IS USED BY BOTH:
  * the notebook (Garbage_Classification.ipynb) -> to build the features for training
  * the Streamlit app (app.py)                  -> to build the features for a new photo

Using the same file guarantees that a photo is processed in EXACTLY the same way
during training and during prediction (no "training/serving mismatch").

Contents
--------
1. Settings (constants)
2. Image loading           -> load_rgb
3. Traditional features    -> hog_color_features   (HOG + HSV colour histogram)
4. Transformer features    -> load_deit, deit_embeddings   (frozen DeiT-Tiny)
5. Notebook helpers        -> extract_split_features, load_cached_split (resumable cache)
6. Prediction helpers      -> class_probabilities, WastePredictor
"""

import io
import json
import glob
import os
import time

import numpy as np
from PIL import Image, ImageOps
from skimage.feature import hog

# ----------------------------------------------------------------------------
# 1. SETTINGS
# ----------------------------------------------------------------------------
MODEL_ID = "facebook/deit-tiny-patch16-224"          # pretrained Vision Transformer (frozen)
CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

MAX_SIDE = 512                  # big photos are shrunk so that their longest side is <= 512 px
HOG_IMAGE_SIZE = (128, 128)     # image size used for HOG and the colour histogram
HOG_PARAMS = dict(              # HOG settings (see the notebook for a simple explanation)
    orientations=9,
    pixels_per_cell=(16, 16),
    cells_per_block=(2, 2),
    block_norm="L2-Hys",
)
HIST_BINS = 16                  # bins per HSV channel in the colour histogram

# 128/16 = 8 cells per side -> 7 x 7 blocks x (2*2*9 = 36 values) = 1764 HOG values
# 3 channels x 16 bins = 48 colour values
HOG_FEATURE_DIM = 7 * 7 * 2 * 2 * HOG_PARAMS["orientations"] + 3 * HIST_BINS   # = 1812


# ----------------------------------------------------------------------------
# 2. IMAGE LOADING  (used for training images AND for photos uploaded in the app)
# ----------------------------------------------------------------------------
def load_rgb(source, max_side=MAX_SIDE):
    """
    Turn many kinds of input into a clean RGB PIL image.

    `source` can be: a PIL image, raw bytes, a Hugging Face image dict
    ({"bytes": ..., "path": ...}), a file path or a file-like object.

    Steps: open -> (JPEG only) decode at reduced size for speed -> fix phone rotation
    (EXIF) -> remove transparency -> convert to RGB -> shrink to max_side.
    """
    if isinstance(source, Image.Image):
        img = source
    else:
        if isinstance(source, dict):                       # Hugging Face "decode=False" row
            source = source.get("bytes") or source.get("path")
        if isinstance(source, (bytes, bytearray)):
            source = io.BytesIO(source)
        img = Image.open(source)

    img.draft("RGB", (max_side, max_side))                 # speeds up huge JPEGs (no-op otherwise)
    img = ImageOps.exif_transpose(img)                     # respect the camera orientation

    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        img = img.convert("RGBA")                          # transparent PNG -> white background
        background = Image.new("RGB", img.size, (255, 255, 255))
        background.paste(img, mask=img.split()[-1])
        img = background
    else:
        img = img.convert("RGB")

    img.thumbnail((max_side, max_side))                    # keeps the aspect ratio
    return img


# ----------------------------------------------------------------------------
# 3. TRADITIONAL FEATURES: HOG (shape/edges) + colour histogram (colour)
# ----------------------------------------------------------------------------
def hog_color_features(img):
    """Return one feature vector (length 1812) = HOG (edges/shape) + HSV colour histogram."""
    small = img.resize(HOG_IMAGE_SIZE, Image.Resampling.BILINEAR)

    # --- HOG on the grayscale image (captures edges and shapes) ---
    gray = np.asarray(small.convert("L"), dtype=np.float32) / 255.0
    hog_vector = hog(gray, feature_vector=True, **HOG_PARAMS)

    # --- Colour histogram in HSV space (captures colours), normalised to sum to 1 ---
    hsv = np.asarray(small.convert("HSV"))
    histograms = []
    for channel in range(3):
        counts, _ = np.histogram(hsv[..., channel], bins=HIST_BINS, range=(0, 256))
        histograms.append(counts / counts.sum())

    return np.concatenate([hog_vector] + histograms).astype(np.float32)


# ----------------------------------------------------------------------------
# 4. TRANSFORMER FEATURES: frozen DeiT-Tiny embeddings
# ----------------------------------------------------------------------------
def load_deit(device=None, processor_dir=None, revision=None):
    """
    Load the pretrained DeiT-Tiny model + its image pre-processor.
    The model is FROZEN: we only read its output, we never train it.
    If `processor_dir` exists, the pre-processor settings are read from there
    (saved by the notebook) so that inference uses exactly the training settings.
    """
    import torch
    from transformers import AutoImageProcessor, AutoModel

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    if processor_dir and os.path.isdir(processor_dir):
        processor = AutoImageProcessor.from_pretrained(processor_dir, use_fast=False)
    else:
        processor = AutoImageProcessor.from_pretrained(MODEL_ID, revision=revision, use_fast=False)

    # add_pooling_layer=False: we do not need the (untrained) pooling head
    model = AutoModel.from_pretrained(MODEL_ID, revision=revision, add_pooling_layer=False)
    model.eval().to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)                    # frozen = no training
    return model, processor, device


def deit_embeddings(images, model, processor, device):
    """
    Convert a list of PIL images into DeiT embeddings (numpy array, shape: [n, 384]).

    DeiT-Tiny may return either 197 tokens (one [CLS] + 196 patches) or
    198 tokens (a [CLS], a distillation token, and 196 patches). The
    distillation token, when present, is excluded from the patch average.
    Embedding = [CLS token] + [average of patch tokens].
    """
    import torch

    inputs = processor(images=images, return_tensors="pt")          # resize, crop, normalise
    pixel_values = inputs["pixel_values"].to(device)

    with torch.inference_mode():                                    # no gradients, faster, less memory
        hidden = model(pixel_values=pixel_values).last_hidden_state
        patch_size = model.config.patch_size
        if isinstance(patch_size, (tuple, list)):
            patch_h, patch_w = patch_size
        else:
            patch_h = patch_w = patch_size
        image_h, image_w = pixel_values.shape[-2:]
        if image_h % patch_h or image_w % patch_w:
            raise ValueError(f"Input size {(image_h, image_w)} is not divisible by patch size {(patch_h, patch_w)}")
        patch_count = (image_h // patch_h) * (image_w // patch_w)
        prefix_count = hidden.shape[1] - patch_count
        if prefix_count not in (1, 2):
            raise ValueError(
                f"Unexpected DeiT token count {hidden.shape[1]}: expected {patch_count + 1} "
                f"(CLS + patches) or {patch_count + 2} (CLS + distillation + patches)")
        cls_token = hidden[:, 0]
        patch_mean = hidden[:, prefix_count:].mean(dim=1)
        embedding = torch.cat([cls_token, patch_mean], dim=1)

    return embedding.float().cpu().numpy()


# ----------------------------------------------------------------------------
# 5. NOTEBOOK HELPERS: resumable feature cache
# ----------------------------------------------------------------------------
def check_cache_config(cache_dir, config):
    """Make sure an old cache made with different settings is never reused by mistake."""
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, "cache_config.json")
    config = json.loads(json.dumps(config, default=str))            # make it JSON-comparable
    if os.path.exists(path):
        with open(path) as f:
            old = json.load(f)
        if old != config:
            raise RuntimeError(
                "The feature cache in '%s' was created with DIFFERENT settings.\n"
                "Delete that folder (or change RUN_DIR) and run again." % cache_dir)
    else:
        with open(path, "w") as f:
            json.dump(config, f, indent=2)


def _chunk_is_valid(path):
    """True if a cached chunk exists and can be read completely (protects against half-written files)."""
    if not os.path.exists(path):
        return False
    try:
        with np.load(path) as z:
            _ = z["labels"], z["hog"], z["deit"], z["idx"]
        return True
    except Exception:
        return False


def extract_split_features(ds_split, split_name, cache_dir, embed_fn, deit_dim,
                           chunk_size=1000, batch_size=64):
    """
    Extract HOG+colour AND DeiT features for every image of one split and cache them on disk.

    * Images are read in chunks of `chunk_size`, so the full dataset never sits in RAM.
    * Every finished chunk is saved as its own .npz file. If the notebook stops,
      running this function again SKIPS finished chunks (resumable).
    * Each image is decoded only once and used for both feature types.
    * Unreadable images are skipped and counted (they are not silently replaced).
    """
    from tqdm.auto import tqdm

    n = len(ds_split)
    os.makedirs(cache_dir, exist_ok=True)
    already_done = failed_total = 0

    with tqdm(total=n, desc=f"{split_name:<10}", unit="img") as bar:
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            path = os.path.join(cache_dir, f"{split_name}_{start:07d}.npz")

            if _chunk_is_valid(path):                       # resume: skip finished chunks
                bar.update(end - start)
                already_done += 1
                continue

            rows = ds_split[start:end]                      # one chunk only (not the whole dataset)
            images, labels = rows["image"], rows["label"]
            hog_parts, deit_parts, label_list, index_list, failed = [], [], [], [], 0

            for b in range(0, len(images), batch_size):
                pil_batch, kept = [], []
                for j in range(b, min(b + batch_size, len(images))):
                    try:
                        pil_batch.append(load_rgb(images[j]))
                        kept.append(j)
                    except Exception:
                        failed += 1                         # corrupt image -> skipped and counted
                if pil_batch:
                    hog_parts.append(np.stack([hog_color_features(im) for im in pil_batch]))
                    deit_parts.append(embed_fn(pil_batch))
                    label_list.extend(int(labels[j]) for j in kept)
                    index_list.extend(start + j for j in kept)
                bar.update(min(b + batch_size, len(images)) - b)

            hog_arr = np.concatenate(hog_parts) if hog_parts else np.zeros((0, HOG_FEATURE_DIM), np.float32)
            deit_arr = np.concatenate(deit_parts) if deit_parts else np.zeros((0, deit_dim), np.float32)
            tmp_path = path + ".tmp.npz"                    # write to a temp file, then rename (atomic)
            np.savez(tmp_path, hog=hog_arr, deit=deit_arr,
                     labels=np.array(label_list, dtype=np.int64),
                     idx=np.array(index_list, dtype=np.int64), failed=failed)
            os.replace(tmp_path, path)
            failed_total += failed

    print(f"[{split_name}] chunks reused from cache: {already_done}, "
          f"newly extracted images with errors: {failed_total}")


def load_cached_split(split_name, cache_dir):
    """Load all cached chunks of one split and join them into big arrays."""
    files = sorted(glob.glob(os.path.join(cache_dir, f"{split_name}_*.npz")))
    files = [f for f in files if not f.endswith(".tmp.npz")]
    if not files:
        raise FileNotFoundError(f"No cached features for split '{split_name}' in {cache_dir}")
    parts = {"hog": [], "deit": [], "labels": [], "idx": []}
    failed = 0
    for f in files:
        with np.load(f) as z:
            for key in parts:
                parts[key].append(z[key])
            failed += int(z["failed"])
    out = {key: np.concatenate(value) for key, value in parts.items()}
    out["failed"] = failed
    return out


# ----------------------------------------------------------------------------
# 6. PREDICTION HELPERS (used by the notebook Application Phase AND by app.py)
# ----------------------------------------------------------------------------
def class_probabilities(model, X, temperature=1.0):
    """
    Return (probabilities [n, n_classes], kind_of_confidence).

    * Logistic Regression / Random Forest have predict_proba -> real probabilities.
    * Linear SVM has no probabilities -> we turn its decision scores into probabilities with
      a softmax. `temperature` (fitted on the validation set in the notebook) rescales the
      scores so that the confidence is more realistic.
    """
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X), "probability"
    scores = model.decision_function(X) / float(temperature)
    scores = scores - scores.max(axis=1, keepdims=True)    # numerical stability
    exp_scores = np.exp(scores)
    return exp_scores / exp_scores.sum(axis=1, keepdims=True), "calibrated_softmax_of_svm_scores"


class WastePredictor:
    """
    Loads the saved best model + feature extractor settings and predicts the waste class
    of ONE image (PIL image, bytes, file path, file-like object or Hugging Face image dict).
    """

    def __init__(self, artifact_dir="artifacts", device=None):
        import joblib

        self.artifact_dir = artifact_dir
        with open(os.path.join(artifact_dir, "model_config.json")) as f:
            self.config = json.load(f)

        self.class_names = self.config["class_names"]
        self.feature_type = self.config["feature_type"]            # "hog" or "deit"
        self.temperature = self.config.get("temperature", 1.0)
        self.model = joblib.load(os.path.join(artifact_dir, self.config["classifier_file"]))
        if hasattr(self.model, "n_jobs"):
            self.model.n_jobs = 1          # Random Forest: no thread start-up cost for a single image

        # The class order learned by the classifier must match the class-name list.
        if list(self.model.classes_) != list(range(len(self.class_names))):
            raise ValueError("Classifier classes do not match class_names in model_config.json")

        self.deit = None
        if self.feature_type == "deit":
            model, processor, device = load_deit(
                device=device,
                processor_dir=os.path.join(artifact_dir, "deit_processor"),
                revision=self.config.get("deit_revision"))
            self.deit = (model, processor, device)

    def _features(self, img):
        if self.feature_type == "hog":
            return hog_color_features(img)[None, :]
        model, processor, device = self.deit
        return deit_embeddings([img], model, processor, device)

    def predict(self, source, top_k=3):
        """Return a dictionary with the predicted label, confidence and all class probabilities."""
        img = load_rgb(source)
        probs, kind = class_probabilities(self.model, self._features(img), self.temperature)
        probs = probs[0]
        order = np.argsort(probs)[::-1]
        return {
            "label": self.class_names[int(order[0])],
            "confidence": float(probs[order[0]]),
            "confidence_kind": kind,
            "probabilities": {self.class_names[i]: float(probs[i]) for i in range(len(probs))},
            "top": [(self.class_names[int(i)], float(probs[i])) for i in order[:top_k]],
            "image": img,
        }
