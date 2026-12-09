"""Isolated Transformers SAM 3 image provider, not a task-completion judge."""

from dataclasses import dataclass
from pathlib import Path
import math
import time

import numpy as np


class ModelUnavailable(RuntimeError):
    pass


@dataclass
class Segmentation:
    instances: list[dict]
    masks: list[np.ndarray]
    latency_ms: float


def pack_instances(result, size):
    """Convert original-image pixel boxes to the existing Unity coordinate convention."""
    width, height = size
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive")
    masks, boxes, scores = result["masks"], result["boxes"], result["scores"]
    if not len(masks) == len(boxes) == len(scores):
        raise ValueError("SAM 3 output lengths differ")
    instances, accepted_masks = [], []
    for box, score, mask in zip(boxes, scores, masks):
        def array(value):
            return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)

        coords = array(box).astype(float).reshape(-1)
        confidence = float(score)
        if len(coords) != 4 or not np.isfinite(coords).all() or not math.isfinite(confidence):
            raise ValueError("Non-finite or malformed SAM 3 prediction")
        if not 0 <= confidence <= 1:
            raise ValueError("Score outside [0,1]")
        left, top, right, bottom = coords
        left, right = np.clip([left, right], 0, width).tolist()
        top, bottom = np.clip([top, bottom], 0, height).tolist()
        binary = array(mask)
        if binary.ndim == 3 and binary.shape[0] == 1:
            binary = binary[0]
        if binary.shape != (height, width):
            raise ValueError("Mask is not in original-image coordinates")
        if not np.isfinite(binary).all() or not np.isin(binary, [0, 1]).all():
            raise ValueError("Expected a postprocessed binary mask")
        binary = binary.astype(bool)
        if right <= left or bottom <= top or not binary.any():
            continue
        instances.append({
            "instance_id": len(instances),
            "score": confidence,
            "box_xyxy_pixels": [left, top, right, bottom],
            "bbox_1000": [left / width * 1000, top / height * 1000,
                          right / width * 1000, bottom / height * 1000],
            "unity_viewport": {"viewportX": (left + right) / (2 * width),
                               "viewportY": 1 - (top + bottom) / (2 * height),
                               "width": (right - left) / width,
                               "height": (bottom - top) / height},
            "mask_area_pixels": int(binary.sum()),
            "provenance": "sam3_transformers",
        })
        accepted_masks.append(binary)
    return instances, accepted_masks


class Sam3Segmenter:
    """Load once in a separate process; calls are serial, with no network by default."""

    def __init__(self, model_path, device="cuda", threshold=0.5,
                 mask_threshold=0.5, allow_download=False, precision="float32"):
        if precision not in ('float32', 'bfloat16'):
            raise ValueError('Unsupported SAM precision')
        if not 0 < threshold < 1 or not 0 < mask_threshold < 1:
            raise ValueError("Thresholds must be between 0 and 1")
        if not allow_download and not Path(model_path).is_dir():
            raise ModelUnavailable(
                "Local SAM 3 model directory is missing. Obtain approved facebook/sam3 "
                "weights, then download the Transformers checkpoint. No fallback model is used."
            )
        if not allow_download and not (Path(model_path) / "config.json").is_file():
            raise ModelUnavailable(
                "SAM 3 config.json is missing. facebook/sam3 requires approved Hugging Face "
                "access; download the Transformers files after approval."
            )
        import torch
        from transformers import Sam3Model, Sam3Processor

        self.torch = torch
        self.device = torch.device(device)
        self.compute_dtype = getattr(torch, precision)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ModelUnavailable("CUDA unavailable in this interpreter; use .venv-sam3")
        self.threshold, self.mask_threshold = threshold, mask_threshold
        start = time.perf_counter()
        self.processor = Sam3Processor.from_pretrained(
            str(model_path), local_files_only=not allow_download
        )
        self.model = Sam3Model.from_pretrained(
            str(model_path), local_files_only=not allow_download,
            attn_implementation="sdpa", dtype=self.compute_dtype,
        ).to(self.device).eval()
        self.sync()
        self.load_ms = (time.perf_counter() - start) * 1000

    def sync(self):
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)

    def segment(self, image, prompt):
        if not prompt.strip():
            raise ValueError("A non-empty concept prompt is required")
        self.sync()
        start = time.perf_counter()
        inputs = self.processor(images=image.convert("RGB"), text=prompt,
                                return_tensors="pt").to(self.device)
        for key, value in inputs.items():
            if self.torch.is_floating_point(value):
                inputs[key] = value.to(dtype=self.compute_dtype)
        with self.torch.inference_mode(), self.torch.autocast(
                device_type=self.device.type, dtype=self.compute_dtype,
                enabled=self.compute_dtype != self.torch.float32):
            outputs = self.model(**inputs)
            result = self.processor.post_process_instance_segmentation(
                outputs, threshold=self.threshold, mask_threshold=self.mask_threshold,
                target_sizes=inputs["original_sizes"].tolist(),
            )[0]
        instances, masks = pack_instances(result, image.size)
        self.sync()
        return Segmentation(instances, masks, (time.perf_counter() - start) * 1000)

    def segment_many(self, image, prompts):
        """Reuse one image embedding across concepts, never across camera frames."""
        if not 1 <= len(prompts) <= 2 or any(not p.strip() for p in prompts):
            raise ValueError('Expected one or two non-empty prompts')
        self.sync()
        start = time.perf_counter()
        inputs = self.processor(images=image.convert('RGB'), return_tensors='pt').to(self.device)
        pixels = inputs['pixel_values'].to(dtype=self.compute_dtype)
        packed = []
        with self.torch.inference_mode(), self.torch.autocast(
                device_type=self.device.type, dtype=self.compute_dtype,
                enabled=self.compute_dtype != self.torch.float32):
            vision = self.model.get_vision_features(pixel_values=pixels)
            for prompt in prompts:
                text = self.processor(text=prompt, return_tensors='pt').to(self.device)
                output = self.model(vision_embeds=vision, input_ids=text['input_ids'],
                                    attention_mask=text.get('attention_mask'))
                result = self.processor.post_process_instance_segmentation(output,
                    threshold=self.threshold, mask_threshold=self.mask_threshold,
                    target_sizes=inputs['original_sizes'].tolist())[0]
                packed.append(pack_instances(result, image.size))
        self.sync()
        per_prompt = (time.perf_counter()-start)*1000/len(prompts)
        return [Segmentation(instances, masks, per_prompt) for instances, masks in packed]
