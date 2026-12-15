"""Run the released μVLM-b INT8 checkpoint on one image or COCO Karpathy test."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from importlib.util import module_from_spec, spec_from_file_location
import io
import json
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parent


def load_runner(device):
    if (sys.platform != "linux" or platform.machine() != "x86_64" or
            platform.python_implementation() != "CPython" or sys.version_info[:2] != (3, 12)):
        raise SystemExit("The caption runtime requires Linux x86-64 and CPython 3.12.")
    for name in ("uvlm-b-int8.safetensors", "_uvlm.so", "vocab.json"):
        if not (ROOT / name).is_file():
            raise SystemExit(f"Missing {name}. See README.md for the download links.")
    spec = spec_from_file_location("_uvlm", ROOT / "_uvlm.so")
    runtime = module_from_spec(spec)
    spec.loader.exec_module(runtime)
    return runtime.Runner(ROOT / "uvlm-b-int8.safetensors", device)


def preprocess(path):
    from PIL import Image
    import numpy as np
    import torch

    buf = io.BytesIO()
    with Image.open(path) as im:
        rgb = im.convert("RGB").resize((256, 256), Image.Resampling.BICUBIC)
        rgb.save(buf, "JPEG", quality=90, subsampling=2)
    buf.seek(0)
    with Image.open(buf) as jpeg:
        return torch.from_numpy(np.array(jpeg)).permute(2, 0, 1)


def decode(ids, vocab):
    words = []
    for token in ids:
        if token == 2:
            break
        if token not in (0, 1):
            words.append(vocab[token])
    return " ".join(words)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--image", type=Path, help="Caption a single local image")
    mode.add_argument("--images", type=Path, help="Directory with original COCO val2014 JPEGs")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--beam", type=int, choices=[1, 3, 5], default=5,
                        help="Beam width. Use 1 for greedy decoding (default 5).")
    parser.add_argument("--out", type=Path, default=Path("predictions.json"))
    args = parser.parse_args()
    if args.image:
        items = [(None, args.image)]
    else:
        if args.out.exists():
            parser.error("Output already exists. Choose another --out path.")
        rows = json.loads((ROOT / "data/references.json").read_text(encoding="utf-8"))
        ids = sorted({r["image_id"] for r in rows})
        if len(ids) != 5000 or len(ids) != len(rows):
            parser.error("The test split must have 5,000 unique IDs.")
        items = [(i, args.images / f"COCO_val2014_{i:012d}.jpg") for i in ids]
    for _, path in items:
        if not path.is_file():
            parser.error(f"Missing image {path}")

    import torch
    torch.set_num_threads(4)
    if args.device == "cuda" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        parser.error("Use a BF16-capable CUDA GPU, or pass --device cpu for a CPU check.")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    runner = load_runner(args.device)
    vocab = json.loads((ROOT / "vocab.json").read_text(encoding="utf-8"))
    predictions = []
    with torch.inference_mode(), ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(items), 16):
            batch = items[start:start + 16]
            raw = torch.stack(list(pool.map(preprocess, [p for _, p in batch])))
            x = raw.to(args.device).float() / 255.0
            mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            x = ((x - mean) / std).to(memory_format=torch.channels_last)
            tokens = runner.predict(x, args.beam).cpu().tolist()
            for (i, _), seq in zip(batch, tokens, strict=True):
                caption = decode(seq, vocab)
                if args.image:
                    print(caption)
                    return
                predictions.append({"image_id": i, "caption": caption})
            if start % 400 == 0:
                print(f"{len(predictions)} / {len(items)}", file=sys.stderr, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(predictions, f)
    print(f"Wrote {len(predictions)} captions to {args.out}")


if __name__ == "__main__":
    main()
