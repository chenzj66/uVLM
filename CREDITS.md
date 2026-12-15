# Sources and credits

## COCO

[COCO Consortium](https://cocodataset.org/dataset/termsofuse.htm) caption annotations are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We selected the 5,000 [Karpathy test](https://cs.stanford.edu/people/karpathy/deepimagesent/) images from MS COCO val2014, grouped their 25,010 human captions by image ID, and reformatted the records as JSON. The reference captions are independent of the generated outputs. The README shows one human reference per image.

## Photographs

These three COCO JPEGs are unchanged. Each is licensed by its photographer under [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). The display size is adjusted in the README.

| COCO ID | Photo | Photographer |
| --- | --- | --- |
| [26942](data/26942.jpg) | [Being Stared at by the cat](https://www.flickr.com/photos/randynose/6066118824/) | [RandyNose](https://www.flickr.com/photos/randynose/) |
| [459374](data/459374.jpg) | [Hydrant](https://www.flickr.com/photos/chrisostermann/1283521760/) | [chrisostermann](https://www.flickr.com/photos/chrisostermann/) |
| [210273](data/210273.jpg) | [Wuhan &#124; Bussirong](https://www.flickr.com/photos/toehk/5336041838/) | [toehk](https://www.flickr.com/photos/toehk/) |

## Comparison captions

The [NeuralTalk model zoo](https://cs.stanford.edu/people/karpathy/neuraltalk/) documents Andrej Karpathy’s COCO VGG + LSTM demo with greedy decoding. We matched the COCO ID in each image filename to the corresponding candidate text in the [public demo results](https://cs.stanford.edu/people/karpathy/deepimagesent/generationdemo/result_struct.json). Ellipses mark omitted text. The examples were selected to illustrate specific errors and use different decoding settings. They do not estimate a corpus-wide performance gap.

**ConvNeXt V2 Pico + Transformer** is an in-house captioning baseline with a two-layer Transformer decoder and tied input and output embeddings. It uses INT8 weights, 224 × 224 input images and beam 3. We matched the original predictions by COCO image ID. Only its three example captions are included.

## Evaluation tools

[PyTorch](https://pytorch.org/), [safetensors](https://github.com/huggingface/safetensors), [Pillow](https://python-pillow.org/), [NumPy](https://numpy.org/), [pycocoevalcap](https://github.com/salaniz/pycocoevalcap), [Stanford CoreNLP](https://stanfordnlp.github.io/CoreNLP/), METEOR and [SPICE](https://panderson.me/spice/) are obtained separately under their own terms. The [μVLM Research License](LICENSE) applies only to the project's own materials.
