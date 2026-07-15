import cv2
import base64
import numpy as np
import torch
from torchvision import models, transforms
from torchvision.models import MobileNet_V2_Weights
from PIL import Image
import io
from transformers import BlipProcessor, BlipForConditionalGeneration

# ── Load model once at import time (not per-request) ──
_device = torch.device("cpu")  # offline/local, no GPU needed for this scale

_weights = MobileNet_V2_Weights.IMAGENET1K_V1
_model = models.mobilenet_v2(weights=_weights)
_model.eval()
_model = _model.to(_device)

_class_names = _weights.meta["categories"]

# Strip the final classification layer — keep only the feature extractor
_feature_extractor = torch.nn.Sequential(
    _model.features,
    torch.nn.AdaptiveAvgPool2d((1, 1))  # pool down to a fixed-size vector
)

_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                          std=[0.229, 0.224, 0.225])
])

# ── BLIP captioning model ──
_caption_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base", local_files_only=True)
_caption_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base", local_files_only=True)
_caption_model.eval()


def _extract_vector_from_pil(pil_image):
    """Core MobileNet feature extraction — takes a PIL image, returns a 1D numpy vector."""
    pil_image = pil_image.convert("RGB")
    tensor = _transform(pil_image).unsqueeze(0).to(_device)

    with torch.no_grad():
        features = _feature_extractor(tensor)   # shape: (1, 1280, 1, 1)
        vector = features.flatten().cpu().numpy()  # shape: (1280,)

    return vector


def encode_image_from_path(image_path):
    try:
        pil_image = Image.open(image_path)
        vector = _extract_vector_from_pil(pil_image)
        return vector.tolist()
    except Exception as e:
        print(f"Error encoding image from path: {e}")
        return None


def encode_image_from_base64(base64_string):
    if "," in base64_string:
        base64_string = base64_string.split(",")[1]
    try:
        img_data = base64.b64decode(base64_string)
        pil_image = Image.open(io.BytesIO(img_data))
        vector = _extract_vector_from_pil(pil_image)
        return vector.tolist()
    except Exception as e:
        print(f"Error decoding base64: {e}")
        return None


def find_similar_images(query_vector, stored_vectors, top_n=5):
    if query_vector is None:
        return []

    query = np.array(query_vector, dtype=np.float64)
    query_norm = np.linalg.norm(query)
    if query_norm == 0:
        return []

    vectors = np.array([entry["vector"] for entry in stored_vectors], dtype=np.float64)
    norms = np.linalg.norm(vectors, axis=1)
    norms[norms == 0] = 1.0

    similarities = np.dot(vectors, query) / (norms * query_norm)
    distances = 1.0 - similarities

    top_indices = np.argsort(distances)[:top_n]

    results = []
    for idx in top_indices:
        entry = stored_vectors[idx]
        distance = float(distances[idx])
        similarity = round((1.0 - distance) * 100, 1)
        results.append({
            "image_id": entry["image_id"],
            "image_name": entry["image_name"],
            "image_path": entry["image_path"],
            "distance": round(distance, 4),
            "similarity": similarity
        })

    return results


def classify_image(base64_string, top_n=5):
    """Classify an image using MobileNetV2 and return top-N labels with confidence."""
    if "," in base64_string:
        base64_string = base64_string.split(",")[1]

    try:
        img_data = base64.b64decode(base64_string)
        pil_image = Image.open(io.BytesIO(img_data)).convert("RGB")
    except Exception as e:
        print(f"Error decoding base64: {e}")
        return None

    tensor = _transform(pil_image).unsqueeze(0).to(_device)

    with torch.no_grad():
        outputs = _model(tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)

    top_probs, top_indices_tensor = probabilities.topk(top_n)
    top_probs = top_probs.squeeze().cpu().numpy()
    top_indices_vals = top_indices_tensor.squeeze().cpu().numpy()

    results = []
    for prob, idx in zip(top_probs, top_indices_vals):
        results.append({
            "label": _class_names[int(idx)],
            "confidence": round(float(prob) * 100, 1)
        })

    return results


def caption_image(base64_string):
    """Generate a detailed natural language caption describing the image using BLIP."""
    if "," in base64_string:
        base64_string = base64_string.split(",")[1]

    try:
        img_data = base64.b64decode(base64_string)
        pil_image = Image.open(io.BytesIO(img_data)).convert("RGB")
    except Exception as e:
        print(f"Error decoding base64: {e}")
        return None

    prompts = [
        "a photo of",
        "the image shows",
        "this picture contains",
    ]

    all_captions = []
    for prompt in prompts:
        inputs = _caption_processor(pil_image, prompt, return_tensors="pt")
        with torch.no_grad():
            output_ids = _caption_model.generate(**inputs, max_new_tokens=150, num_beams=5, no_repeat_ngram_size=3)
        caption = _caption_processor.decode(output_ids[0], skip_special_tokens=True)
        all_captions.append(caption)

    unique_captions = list(dict.fromkeys(all_captions))
    return " ".join(unique_captions)