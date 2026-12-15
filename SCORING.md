# COCO caption scores

The scorer runs on CPU. To check the published captions you need only the JSON files, Python 3.12 and OpenJDK 11. To test a checkpoint, generate a fresh predictions file first and pass its path to the same command.

## Set up once

Run from the repository root in a Linux shell with `java` on your path. If you already have an active Python 3.12 virtual environment, skip the first two lines.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.2.6 pycocoevalcap==1.2
java -version
```

[pycocoevalcap](https://pypi.org/project/pycocoevalcap/1.2/) includes SPICE 1.0. Install its two extra [Stanford CoreNLP 3.6.0](https://central.sonatype.com/artifact/edu.stanford.nlp/stanford-corenlp/3.6.0) dependencies in the virtual environment.

```bash
(
  set -eu
  lib="$(python -c 'from pathlib import Path; from pycocoevalcap.spice import spice; print(Path(spice.__file__).parent / "lib")')"
  tmp="$(mktemp -d)"
  cd "$tmp"
  base=https://repo.maven.apache.org/maven2/edu/stanford/nlp/stanford-corenlp/3.6.0
  for jar in stanford-corenlp-3.6.0.jar stanford-corenlp-3.6.0-models.jar; do
    curl -fSLO --retry 3 --proto '=https' --proto-redir '=https' "$base/$jar"
  done
  mv stanford-corenlp-3.6.0*.jar "$lib/"
  cd /
  rmdir "$tmp"
)
```

For an offline installation, supply `--spice-dir /path/to/spice` with `spice-1.0.jar` and the complete `lib/` directory, including both JARs. The scorer makes no downloads.

## Run

```bash
python score.py --predictions data/int8.json --out scores.json
```

SPICE uses a Java heap of up to 8 GiB. Add `--cache-dir ~/.cache/uvlm/spice` to reuse sentence parses on subsequent runs. Use a separate cache for each concurrent process.

Each input is a JSON array with exactly 5,000 distinct COCO image IDs. Predictions use `{"image_id": 123, "caption": "a dog on a beach"}`. The default [reference file](data/references.json) uses `{"image_id": 123, "captions": ["a dog runs on the sand", "a dog by the sea"]}`. These examples illustrate the format. Order does not matter. Pass `--references PATH` to override the reference file.

The scorer sorts by image ID, applies lowercase Stanford PTB tokenization and the COCO punctuation filter, then multiplies each corpus score by 100. The README columns correspond to `Bleu_1`, `Bleu_4`, `METEOR`, `SPICE` and `CIDEr`. JSON output also includes `Bleu_2`, `Bleu_3` and `ROUGE_L`. Round only for display.

## Inference settings

The checkpoint stores per-channel INT8 weights with floating-point scales and selected higher-precision tensors. The compiled evaluation runtime dequantizes weights as needed. The reported numbers measure caption quality with mixed-precision arithmetic. They do not measure integer-only execution or latency on a μNPU.

| Setting | Value |
| --- | --- |
| Platform | Linux x86-64, CPython 3.12, PyTorch 2.7.0+cu128, RTX 5090 |
| Split | COCO Karpathy test, original val2014 JPEGs, ascending COCO ID |
| Preprocessing | RGB, bicubic resize to 256 × 256, JPEG quality 90 with 4:2:0 subsampling, ImageNet normalization |
| Views | 224 and 256 pixels, each with and without horizontal flip. The 224 view uses antialiased bicubic interpolation of the normalized 256 view. |
| Decoding | Arithmetic mean of the four next-token distributions, up to 20 tokens. Beam widths of 3 and 5, length penalty 0.7. |
| Compute | Batch size 16, CUDA BF16 autocast, FP16 visual features, TF32 matrix multiplication permitted |

The image loader uses only the IDs from the reference file. Human captions are used for scoring. Inference makes no network calls. The runtime is distributed as a Linux CPython 3.12 extension. No training code or framework source is required.

### Verification

We regenerated both runs from the original JPEGs in a separate directory using only the release files. For each beam width, all 5,000 captions matched the original evaluator. Beam 3 and beam 5 differed on 164 images.

| Beam | Predictions | Metrics | Exact matches against original evaluator |
| --- | --- | --- | ---: |
| 3 | [int8-beam3.json](data/int8-beam3.json) | [scores-beam3.json](data/scores-beam3.json) | 5,000 / 5,000 |
| 5 | [int8.json](data/int8.json) | [scores.json](data/scores.json) | 5,000 / 5,000 |

To compare a fresh beam 5 run with the saved captions, run the following from the repository root. For beam 3, use your beam 3 output and `data/int8-beam3.json`. The reference runs used CUDA. CPU mode and other hardware or library versions may produce different captions near a decoding tie.

```bash
python - predictions.json data/int8.json <<'PY'
import sys
from pathlib import Path
from score import read_captions

a, b = (read_captions(Path(p), "caption") for p in sys.argv[1:])
if a.keys() != b.keys():
    raise SystemExit("Different image IDs")
changed = sorted(i for i in a if a[i] != b[i])
print(f"{len(a) - len(changed)} / {len(a)} exact matches")
print("First differing IDs", changed[:10])
PY
```
