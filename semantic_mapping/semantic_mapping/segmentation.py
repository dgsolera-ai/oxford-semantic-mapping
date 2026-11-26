"""Part 1: RGB uint8 -> semantic IDs in the ORIGINAL camera coordinates."""
from dataclasses import dataclass
from pathlib import Path
import json
import time

import cv2
import numpy as np
import yaml

DEFAULT_MODEL = 'nvidia/segformer-b0-finetuned-cityscapes-1024-1024'
DEFAULT_REVISION = '21b3847fae21ddee674abd31129307b6a1235bd9'
CITYSCAPES = ('road', 'sidewalk', 'building', 'wall', 'fence', 'pole',
              'traffic light', 'traffic sign', 'vegetation', 'terrain', 'sky',
              'person', 'rider', 'car', 'truck', 'bus', 'train', 'motorcycle', 'bicycle')


def default_classes_path():
    local = Path(__file__).resolve().parents[1] / 'config' / 'classes.yaml'
    if local.is_file():
        return local
    from ament_index_python.packages import get_package_share_directory
    return Path(get_package_share_directory('semantic_mapping')) / 'config/classes.yaml'


class ClassSchema:
    """Single source of truth for IDs, colors (RGB) and model class mapping."""

    def __init__(self, path=None):
        with open(path or default_classes_path(), encoding='utf-8') as stream:
            self.config = yaml.safe_load(stream)
        self.classes = self.config['classes']
        ids = [c['id'] for c in self.classes]
        if ids != list(range(len(ids))) or len(ids) > 256:
            raise ValueError('Class IDs must be contiguous uint8 values starting at zero')
        self.palette = np.array([c['color'] for c in self.classes], dtype=np.int64)
        if self.palette.shape != (len(ids), 3) or np.any((self.palette < 0) | (self.palette > 255)):
            raise ValueError('Colors must have three RGB values in [0,255]')
        self.palette = self.palette.astype(np.uint8)
        mapping = self.config['model_mapping']['cityscapes']
        if set(mapping) != set(CITYSCAPES) or any(v not in ids for v in mapping.values()):
            raise ValueError('The mapping must cover all 19 Cityscapes classes')
        self.mapping = mapping

    def lookup(self, id2label):
        labels = {int(i): str(name).lower() for i, name in id2label.items()}
        if set(labels) != set(range(19)) or set(labels.values()) != set(CITYSCAPES):
            raise ValueError('Expected a Cityscapes checkpoint with 19 named classes')
        return np.array([self.mapping[labels[i]] for i in range(19)], dtype=np.uint8)

    def colorize(self, labels):
        if labels.ndim != 2 or labels.dtype != np.uint8 or np.any(labels >= len(self.classes)):
            raise ValueError('Expected HxW uint8 labels from the project class schema')
        return self.palette[labels]


@dataclass
class SegmentationResult:
    labels: np.ndarray
    elapsed_ms: float


class Segmenter:
    """Dense SegFormer; RGB input, mono8 output, no hidden CPU fallback.

    Resize affects inference only. Interpolate logits BEFORE argmax to recover
    original resolution. Import model libraries lazily; load weights once.
    """

    def __init__(self, model=DEFAULT_MODEL, device='cuda', width=768, height=576,
                 classes_path=None, confidence_threshold=0.0, local_files_only=False,
                 revision=None):
        import torch
        from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
        if width < 32 or height < 32 or width % 32 or height % 32:
            raise ValueError('Inference dimensions must be positive multiples of 32')
        if not 0 <= confidence_threshold <= 1:
            raise ValueError('confidence_threshold must be in [0,1]')
        self.torch = torch
        self.device = torch.device(device)
        if self.device.type not in ('cpu', 'cuda'):
            raise ValueError('Supported devices: cpu, cuda, cuda:N')
        if self.device.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable; enable GPU or explicitly choose cpu')
        self.schema = ClassSchema(classes_path)
        self.width, self.height = width, height
        self.threshold = confidence_threshold
        if revision is None and model == DEFAULT_MODEL:
            revision = DEFAULT_REVISION
        kwargs = dict(local_files_only=local_files_only, revision=revision)
        self.processor = SegformerImageProcessor.from_pretrained(model, **kwargs)
        self.model = SegformerForSemanticSegmentation.from_pretrained(model, **kwargs)
        self.lut = self.schema.lookup(self.model.config.id2label)
        self.model.to(self.device).eval()
        self.model_id = str(model)
        self.revision = getattr(self.model.config, '_commit_hash', None) or revision
        provenance = Path(model) / 'provenance.json'
        if provenance.is_file():
            metadata = json.loads(provenance.read_text(encoding='utf-8'))
            self.model_id = metadata['model']
            self.revision = metadata['revision']

    def _sync(self):
        if self.device.type == 'cuda':
            self.torch.cuda.synchronize(self.device)

    def predict(self, rgb):
        if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size:
            raise ValueError('Input must be a nonempty HxWx3 RGB uint8 array')
        torch = self.torch
        self._sync()
        start = time.perf_counter()
        inputs = self.processor(images=rgb, return_tensors='pt',
                                size={'height': self.height, 'width': self.width})
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.inference_mode():
            logits = self.model(**inputs).logits
            logits = torch.nn.functional.interpolate(logits, size=rgb.shape[:2],
                                                     mode='bilinear', align_corners=False)
            source_ids = logits.argmax(dim=1)[0].cpu().numpy()
            labels = self.lut[source_ids]
            if self.threshold > 0:
                confidence = logits.softmax(dim=1).amax(dim=1)[0].cpu().numpy()
                labels[confidence < self.threshold] = 0
        self._sync()
        return SegmentationResult(np.ascontiguousarray(labels, dtype=np.uint8),
                                  (time.perf_counter() - start) * 1000)

    def segment(self, rgb):
        """Public interface for Parts 2/3: HxW uint8 labels."""
        return self.predict(rgb).labels


def overlay(rgb, labels, schema, alpha=0.45):
    """RGB visualization; NEVER feed this colored image into projection.py."""
    if rgb.shape[:2] != labels.shape or not 0 <= alpha <= 1:
        raise ValueError('Mismatching dimensions or alpha outside [0,1]')
    return cv2.addWeighted(rgb, 1 - alpha, schema.colorize(labels), alpha, 0)
