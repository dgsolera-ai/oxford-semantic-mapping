#!/usr/bin/env python3
"""Offline segmentation, repeatable GPU benchmark and optional fisheye comparison."""
import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'semantic_mapping'))
import cv2
import numpy as np
from semantic_mapping.segmentation import DEFAULT_MODEL, Segmenter, overlay
from semantic_mapping.fisheye import FisheyeRectifier
from semantic_mapping.projection import load_calibration


def write_rgb(path, rgb):
    if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise OSError(f'Cannot write {path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('images', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--model', default=DEFAULT_MODEL)
    parser.add_argument('--revision')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--width', type=int, default=768)
    parser.add_argument('--height', type=int, default=576)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--local-files-only', action='store_true')
    parser.add_argument('--confidence-threshold', type=float, default=0.0)
    parser.add_argument('--calibration', type=Path, help='Enable raw/rectified comparison')
    parser.add_argument('--camera', default='cam0', choices=['cam0', 'cam1', 'cam2'])
    parser.add_argument('--balance', type=float, default=0.0)
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats < 1 or args.limit < 0:
        parser.error('warmup/limit >= 0 and repeats >= 1 required')
    paths = ([args.images] if args.images.is_file() else
             sorted(p for p in args.images.rglob('*') if p.suffix.lower() in ('.png', '.jpg', '.jpeg')))
    if args.limit:
        paths = paths[:args.limit]
    if not paths:
        parser.error('No input images found')
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Use an empty output folder to avoid mixing experiments')
    args.output.mkdir(parents=True, exist_ok=True)
    segmenter = Segmenter(args.model, args.device, args.width, args.height,
                          confidence_threshold=args.confidence_threshold,
                          local_files_only=args.local_files_only, revision=args.revision)
    rectifier = FisheyeRectifier(load_calibration(str(args.calibration), args.camera), args.balance) if args.calibration else None
    read_rgb = lambda p: cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    first = read_rgb(paths[0])
    for _ in range(args.warmup):
        segmenter.segment(first)
    if segmenter.device.type == 'cuda':
        segmenter.torch.cuda.reset_peak_memory_stats(segmenter.device)
    rows, comparisons = [], []
    for index, path in enumerate(paths):
        rgb = read_rgb(path)
        prefix = f'{index:04d}_{path.stem}'
        raw = None
        for mode in (['raw', 'rectified'] if rectifier else ['raw']):
            for repetition in range(args.repeats):
                segmenter._sync()
                start = time.perf_counter()
                image = rgb if mode == 'raw' else rectifier.rectify(rgb)
                result = segmenter.predict(image)
                labels = result.labels if mode == 'raw' else rectifier.restore_labels(result.labels)
                total_ms = (time.perf_counter() - start) * 1000
                rows.append(dict(image=str(path), mode=mode, repeat=repetition,
                                 segment_ms=result.elapsed_ms, total_ms=total_ms,
                                 labeled_fraction=float(np.mean(labels != 0))))
            if not cv2.imwrite(str(args.output / f'{prefix}_{mode}_labels.png'), labels):
                raise OSError('Could not save label image')
            write_rgb(args.output / f'{prefix}_{mode}_overlay.jpg', overlay(rgb, labels, segmenter.schema))
            if mode == 'raw':
                raw = labels
            else:
                h, w = labels.shape
                yy, xx = np.mgrid[:h, :w]
                central = (np.abs(xx-(w-1)/2) <= w/4) & (np.abs(yy-(h-1)/2) <= h/4)
                compare = {'image': str(path), 'valid_fraction': float(rectifier.valid.mean())}
                for region, mask in [('all', rectifier.valid), ('center', rectifier.valid & central), ('border', rectifier.valid & ~central)]:
                    compare[region + '_pixels'] = int(mask.sum())
                    compare[region + '_disagreement'] = float(np.mean(raw[mask] != labels[mask])) if mask.any() else None
                comparisons.append(compare)
                write_rgb(args.output / f'{prefix}_rectified_input.jpg', image)
                cv2.imwrite(str(args.output / f'{prefix}_comparison_valid.png'), rectifier.valid.astype(np.uint8)*255)
        print(f'{index+1}/{len(paths)} {path.name}', flush=True)
    with open(args.output / 'timings.csv', 'w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    import transformers
    import torch
    summary = {'model': segmenter.model_id, 'model_path': args.model, 'revision': segmenter.revision,
               'device': str(segmenter.device), 'gpu': torch.cuda.get_device_name(segmenter.device) if segmenter.device.type == 'cuda' else None,
               'torch': torch.__version__, 'transformers': transformers.__version__,
               'python': platform.python_version(), 'opencv': cv2.__version__,
               'input_size': [args.width, args.height], 'precision': 'float32',
               'warmup': args.warmup, 'images': len(paths), 'repeats': args.repeats,
               'confidence_threshold': args.confidence_threshold,
               'camera': args.camera if rectifier else None, 'balance': args.balance if rectifier else None,
               'peak_allocated_mib': torch.cuda.max_memory_allocated(segmenter.device)/2**20 if segmenter.device.type == 'cuda' else None,
               'timing_scope': 'preprocessing + transfer + inference + logits resize + argmax + CPU labels; synchronized CUDA; total adds rectification/backprojection; excludes disk, warmup, model load and ROS transport',
               'accuracy_note': 'Disagreement is NOT accuracy or ground-truth IoU.', 'modes': {}}
    for mode in sorted({r['mode'] for r in rows}):
        values = np.array([r['total_ms'] for r in rows if r['mode'] == mode])
        summary['modes'][mode] = dict(samples=len(values), mean_ms=float(values.mean()), median_ms=float(np.median(values)),
                                      p95_ms=float(np.percentile(values, 95)), throughput_fps=float(1000/values.mean()))
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    if comparisons:
        (args.output / 'fisheye_comparison.json').write_text(json.dumps(comparisons, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
