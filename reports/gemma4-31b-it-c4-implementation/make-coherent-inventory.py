"""Create the OLMo startup reference in an isolated, single-GPU process."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get('CUDA_VISIBLE_DEVICES'):
        raise RuntimeError('Expose only the OLMo GPU with CUDA_VISIBLE_DEVICES before launching.')
    import torch
    assert torch.cuda.device_count() == 1
    root = Path(__file__).resolve().parent
    load = runpy.run_path(str(root/'c4-olmo-bf16.py'))['load_model']
    inventory = runpy.run_path(str(root/'probe.py'))['inventory']
    model, _ = load('allenai/Olmo-3-7B-Instruct', device='cuda:0',
                    revision='6e5971d9eba42665f5bd5a0fcf047f299ce1dccc', precision='nf4')
    reference = inventory(model)
    fingerprint = hashlib.sha256(json.dumps(reference['hashes'], sort_keys=True, separators=(',',':')).encode()).hexdigest()
    assert len(reference['hashes']) == 1253
    assert fingerprint == '4c68e276859804c5740b2d7ceff786b16c09e5f2cf3631d6864f2f43db7786c9', 'OLMo startup inventory differs from the validated production reference.'
    args.output.write_text(json.dumps(reference), encoding='utf-8')
    print('Verified OLMo startup inventory:', fingerprint)


if __name__ == '__main__':
    main()
