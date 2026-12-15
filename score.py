"""Score one generated caption per image on the COCO Karpathy test split."""
import argparse
import contextlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np


def read_captions(path, key):
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or len(rows) != 5000:
        raise ValueError(f"{path} must contain a JSON array of 5,000 records")
    result = {}
    for pos, row in enumerate(rows):
        image_id = row.get("image_id") if isinstance(row, dict) else None
        if type(image_id) is not int or image_id <= 0 or image_id in result:
            raise ValueError(f"{path} record {pos} has an invalid or duplicate image_id")
        captions = row.get(key)
        if key == "caption":
            captions = [captions]
        if not isinstance(captions, list) or not captions or any(
            not isinstance(s, str) or not s.strip() or "|||" in s for s in captions
        ):
            raise ValueError(f"{path} image {image_id} has invalid {key} data")
        result[image_id] = captions
    return result


def tokenize(captions, work):
    from pycocoevalcap.tokenizer import ptbtokenizer as ptb

    ids = sorted(captions)
    lines = [s.replace("\n", " ").replace("\r", " ") for i in ids for s in captions[i]]
    source = work / "captions.txt"
    source.write_text("\n".join(lines), encoding="utf-8")
    jar = Path(ptb.__file__).parent / ptb.STANFORD_CORENLP_3_4_1_JAR
    raw = subprocess.check_output([
        "java", "-Xmx4G", "-cp", str(jar), "edu.stanford.nlp.process.PTBTokenizer",
        "-preserveLines", "-lowerCase", str(source),
    ]).decode("utf-8").splitlines()
    if len(raw) != len(lines):
        raise RuntimeError("PTB tokenizer changed the number of captions")
    punctuation = set(ptb.PUNCTUATIONS)
    tokens = iter(" ".join(w for w in line.rstrip().split(" ") if w not in punctuation)
                  for line in raw)
    return {i: [next(tokens) for _ in captions[i]] for i in ids}


def spice(gts, res, root, cache, work):
    source, output = work / "input.json", work / "scores.json"
    source.write_text(json.dumps([
        {"image_id": i, "test": res[i][0], "refs": gts[i]} for i in gts
    ]), encoding="utf-8")
    cache.mkdir(exist_ok=True, parents=True)
    subprocess.run([
        "java", "-Xmx8G", "-XX:ActiveProcessorCount=8", f"-Djava.io.tmpdir={work}",
        "-jar", "spice-1.0.jar", str(source), "-cache", str(cache.resolve()),
        "-out", str(output), "-subset", "-silent",
    ], cwd=root, check=True, stdout=sys.stderr)
    rows = json.loads(output.read_text(encoding="utf-8"))
    if len(rows) != len(gts) or {int(r["image_id"]) for r in rows} != set(gts):
        raise RuntimeError("SPICE returned incomplete results")
    return float(np.mean([float(r["scores"]["All"]["f"]) for r in rows]))


def score(refs, preds, root, cache):
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.meteor.meteor import Meteor
    from pycocoevalcap.rouge.rouge import Rouge
    from pycocoevalcap.spice import spice as spice_module

    root = root or Path(spice_module.__file__).parent
    for jar in ("spice-1.0.jar", "lib/stanford-corenlp-3.6.0.jar",
                "lib/stanford-corenlp-3.6.0-models.jar"):
        if not (root / jar).is_file():
            raise FileNotFoundError(f"Missing {root / jar}. See SCORING.md for setup.")
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(sys.stderr):
        work = Path(tmp).resolve()
        res, gts = tokenize(preds, work), tokenize(refs, work)
        bleu, _ = Bleu(4).compute_score(gts, res)
        scores = {f"Bleu_{k}": float(val) * 100 for k, val in enumerate(bleu, 1)}
        for name, metric in (("CIDEr", Cider), ("METEOR", Meteor), ("ROUGE_L", Rouge)):
            scores[name] = float(metric().compute_score(gts, res)[0]) * 100
        scores["SPICE"] = spice(gts, res, root, cache or work / "cache", work) * 100
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--references", type=Path,
                        default=Path(__file__).resolve().parent / "data/references.json")
    parser.add_argument("--spice-dir", type=Path, help="Directory with spice-1.0.jar and lib/")
    parser.add_argument("--cache-dir", type=Path, help="Reuse parsed sentences across SPICE runs")
    parser.add_argument("--out", type=Path, help="Also write scores to this JSON file")
    args = parser.parse_args()
    if args.out and args.out.resolve() in {args.predictions.resolve(), args.references.resolve()}:
        parser.error("--out must differ from the input paths")
    refs = read_captions(args.references, "captions")
    preds = read_captions(args.predictions, "caption")
    if preds.keys() != refs.keys():
        parser.error("Prediction IDs must match the 5,000 reference IDs exactly")
    if not shutil.which("java"):
        parser.error("Install OpenJDK 11 and put java on PATH")
    scores = score(refs, preds, args.spice_dir, args.cache_dir)
    result = json.dumps({"images": len(preds), "metrics_percent_scale": scores},
                        allow_nan=False, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
