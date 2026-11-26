#!/usr/bin/env python3
"""Download a pinned model snapshot for reproducible offline laboratory demos."""
import argparse
import json
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='nvidia/segformer-b0-finetuned-cityscapes-1024-1024')
    parser.add_argument('--revision', default='21b3847fae21ddee674abd31129307b6a1235bd9',
                        help='For a different model also specify its revision')
    parser.add_argument('--output', type=Path, default=Path('data/models/segformer-b0-cityscapes'))
    args = parser.parse_args()
    revision = HfApi().model_info(args.model, revision=args.revision).sha
    snapshot_download(args.model, revision=revision, local_dir=args.output,
                      allow_patterns=['config.json', 'preprocessor_config.json', '*.safetensors', 'pytorch_model.bin'])
    (args.output / 'provenance.json').write_text(json.dumps({'model': args.model, 'revision': revision}, indent=2))
    print(f'Model: {args.output}; exact revision: {revision}')


if __name__ == '__main__':
    main()
