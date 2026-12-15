<div align="center">

<img src="data/header.svg" alt="μVLM · A Vision Language Model for μNPUs · CVPR 2026" width="100%">

Image captioning for embedded AI &nbsp; · &nbsp; 29.0M parameters &nbsp; · &nbsp; 29.69 MB INT8 checkpoint

[**Full bundle**](https://github.com/chenzj66/uVLM/releases/download/v1.0.0/uVLM-b-INT8-v1.0.0.zip) &nbsp; / &nbsp; [🤗 Hugging Face](https://huggingface.co/AnyEdge/uVLM-b-INT8) &nbsp; / &nbsp; [Weights](https://github.com/chenzj66/uVLM/releases/download/v1.0.0/uvlm-b-int8.safetensors) &nbsp; / &nbsp; [Runtime](https://github.com/chenzj66/uVLM/releases/download/v1.0.0/_uvlm.so) &nbsp; / &nbsp; [Paper](https://openaccess.thecvf.com/content/CVPR2026/papers/Chen_mVLM_A_Vision_Language_Model_for_mNPUs_CVPR_2026_paper.pdf) &nbsp; / &nbsp; [Reproduce](#reproduce) &nbsp; / &nbsp; [License](#license)

</div>

## COCO Karpathy test

**μVLM-b INT8** pairs OverMod with a Mamba-based AttSSM decoder. Both runs use the same weights and four image views. We scored 5,000 images against 25,010 human captions. Scores are scaled by 100.

| Decoding | BLEU-1 | BLEU-4 | METEOR | SPICE | CIDEr |
|:--|--:|--:|--:|--:|--:|
| [Beam 3](data/scores-beam3.json) | 78.33 | 36.62 | 27.38 | **20.83** | 118.00 |
| [Beam 5](data/scores.json) · default | **78.34** | **36.66** | **27.39** | 20.82 | **118.13** |

[Beam 3 captions](data/int8-beam3.json) · [Beam 5 captions](data/int8.json) · [Ground truth](data/references.json) · [Scoring guide](SCORING.md)

## Caption gallery

These examples highlight three errors made by both baselines. The **ConvNeXt V2 Pico + Transformer** baseline uses a two-layer decoder, INT8 weights and beam 3. [NeuralTalk](https://cs.stanford.edu/people/karpathy/neuraltalk/) uses VGG + LSTM with greedy decoding.

<table>
<tr>
<td align="center" width="33%"><img src="data/26942.jpg" alt="A tabby cat sitting on a wooden chair next to a table" width="100%"><br><sub>COCO 26942 · RandyNose</sub></td>
<td align="center" width="33%"><img src="data/459374.jpg" alt="A yellow fire hydrant beside a street at night" width="100%"><br><sub>COCO 459374 · chrisostermann</sub></td>
<td align="center" width="33%"><img src="data/210273.jpg" alt="City buses and cars on a congested road" width="100%"><br><sub>COCO 210273 · toehk</sub></td>
</tr>
<tr>
<td valign="top"><strong>μVLM-b INT8</strong><br>a cat sitting <strong>on a chair</strong> in a room</td>
<td valign="top"><strong>μVLM-b INT8</strong><br>a <strong>yellow fire hydrant</strong> sitting on the side of a street</td>
<td valign="top"><strong>μVLM-b INT8</strong><br>a city street filled with <strong>lots of traffic</strong></td>
</tr>
<tr>
<td valign="top"><sub>GROUND TRUTH</sub><br>A cat sitting in a chair by a table.</td>
<td valign="top"><sub>GROUND TRUTH</sub><br>A yellow fire hydrant that is on the side of the street.</td>
<td valign="top"><sub>GROUND TRUTH</sub><br>A highway filled with lots of traffic and buses.</td>
</tr>
<tr>
<td valign="top"><sub>ConvNeXt V2 Pico + Transformer</sub><br>a cat sitting <strong>on top of a table</strong></td>
<td valign="top"><sub>ConvNeXt V2 Pico + Transformer</sub><br>a group of <strong>construction workers</strong> standing in front of a fire hydrant</td>
<td valign="top"><sub>ConvNeXt V2 Pico + Transformer</sub><br>a group of trucks <strong>parked in a parking lot</strong></td>
</tr>
<tr>
<td valign="top"><sub>NeuralTalk</sub><br>a cat is sitting on a desk next to a laptop</td>
<td valign="top"><sub>NeuralTalk</sub><br>a man is jumping a skateboard in the air</td>
<td valign="top"><sub>NeuralTalk</sub><br>a bunch of luggage …</td>
</tr>
</table>

Beam 3 and beam 5 produced identical μVLM captions for these images. Each column includes one human reference. [Sources and photo credits](CREDITS.md)

## Reproduce

**Check the scores on CPU.** Follow the [scorer setup](SCORING.md#set-up-once) once, then run the following commands. Scoring the saved captions needs neither a GPU nor the weights.

```bash
python score.py --predictions data/int8.json
python score.py --predictions data/int8-beam3.json
```

**Caption an image.** Use glibc-based Linux x86-64 with CPython 3.12. We tested Ubuntu 22.04. For CPU-only inference, substitute `cpu` for `cu128` in the PyTorch index URL. If you have the full bundle, start in its extracted directory and skip the Git and model download steps.

```bash
git clone https://github.com/chenzj66/uVLM.git
cd uVLM
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install numpy==2.2.6 Pillow==11.2.1 safetensors==0.8.0
```

If you cloned the repository, download `uvlm-b-int8.safetensors` and `_uvlm.so` from the [release assets](https://github.com/chenzj66/uVLM/releases/tag/v1.0.0) into the repository root. Try the first image.

```bash
python caption.py --image data/26942.jpg --device cpu
```

> a cat sitting on a chair in a room

**Regenerate all 5,000 captions.** Download and extract the [COCO 2014 validation images](https://s3.amazonaws.com/images.cocodataset.org/zips/val2014.zip). Use the directory containing `COCO_val2014_*.jpg`. Complete the [scorer setup](SCORING.md#set-up-once) in the same environment.

```bash
python caption.py --images /path/to/val2014 --out predictions.json
python score.py --predictions predictions.json --out my-scores.json
```

The default is beam 5. To reproduce the first row, pass `--beam 3 --out beam3.json` and score that file. [Evaluation settings and outputs](SCORING.md#inference-settings)

## License

We release μVLM for **noncommercial academic research, teaching and reproducibility** to advance embedded AI. All commercial use requires prior written authorization. Companies with worldwide gross revenue above **US$100,000** in their most recently completed fiscal year must obtain a paid license. Fees and royalties are negotiated separately.

[Research license](LICENSE) · [Commercial inquiries](mailto:chenzj1@sjtu.edu.cn) · [Third-party credits](CREDITS.md)

<details>
<summary>Cite the paper</summary>

```bibtex
@inproceedings{Chen_2026_CVPR,
  author    = {Chen, Zijie and Fan, Guiyun and Yang, Zhaoxing and Ding, Rong and Jin, Haiming},
  title     = {{\ensuremath{\mu}VLM}: A Vision Language Model for {\ensuremath{\mu}NPUs}},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year      = {2026},
  pages     = {18892--18902}
}
```

</details>
