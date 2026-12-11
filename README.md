# FDG-VLfuse

Referring image segmentation (RIS) for remote sensing imagery, built on a
Swin-Transformer + BERT two-stream backbone with a text-guided fusion decoder.

This codebase supports two datasets: **RRSIS-D** and **RefSegRS** (single-GPU
training and evaluation).

## Method highlights

- **LSMA** (`lib/LSMA.py`): language-steered multi-scale aggregation module
  (`LSMA` / `LSMABlock`), which aggregates pyramid features with
  text-conditioned gates.
- **FDG** (`lib/mask_predictor.py`): frequency-domain gating. A low-pass
  filter is applied to the token spectrum, and the most stable (low-frequency)
  patches are aggregated into a clean foreground cls token before decoding.
- **DSAB** (`lib/backbone.py`): Dual-Branch Semantic Alignment Block used
  inside the multi-modal fusion stage.
- **SITA** (`lib/backbone.py`): Spatial Image Text Attention.
- **VLSEM-PWAM** fusion (`lib/backbone.py`): multi-scale vision-language
  enhancement combined with pixel-word cross-modal attention (PWAM).

The model is exposed through `lib/segmentation.py` as `lavt` and `lavt_one`.
The default configuration (`lavt_one`) keeps the BERT text encoder inside the
network; the decoder is in `lib/mask_predictor.py`.

## Repository layout

```
args.py                 command-line options
train.py                training entry point
test.py                 evaluation entry point
test_vis.py             evaluation + qualitative visualization
benchmark.py            params / FLOPs / FPS measurement
transforms.py           image transforms
utils.py                logging / metric / checkpoint helpers
data/                   dataset adapters (RRSIS-D, RefSegRS)
refer/                  REFER index API (refer.py / refer1.py)
lib/
  segmentation.py       model factory (lavt / lavt_one)
  backbone.py           multi-modal Swin backbone (DSAB, SITA, VLSEM-PWAM)
  LSMA.py               LSMA module
  mask_predictor.py     decoder with FDG foreground cleaning
  _utils.py             LAVT / LAVTOne wrappers
  mmcv_custom/          checkpoint utilities
loss/loss.py            segmentation loss
bert/                   BERT implementation
tools/measure_efficiency.py
```

## Environment

- Python 3.10
- PyTorch 2.9.0 (CUDA build), torchvision
- timm, mmcv-full 1.3.12, mmsegmentation 0.17.0
- pycocotools, opencv-python, scikit-image, nltk
- wandb (optional but enabled by default in `train.py`)

```bash
pip install -r requirements.txt
```

### Pretrained assets

The BERT model and the Swin-B backbone weights are **not included** in this
repository (they are excluded by `.gitignore`). Please download them yourself
and place them at the expected paths:

**1. BERT (`bert-base-uncased/`)**

Download the Hugging Face model <https://huggingface.co/bert-base-uncased> and
put the files under `./bert-base-uncased/` (must contain `config.json`,
`vocab.txt`, and `pytorch_model.bin` or `model.safetensors`):

```bash
# option A: git clone (requires git-lfs)
git clone https://huggingface.co/bert-base-uncased bert-base-uncased

# option B: huggingface hub CLI
huggingface-cli download bert-base-uncased --local-dir bert-base-uncased
```

**2. Swin-B backbone (`pretrained_weights/`)**

Download `swin_base_patch4_window12_384_22k.pth` from the official Swin
Transformer model zoo <https://github.com/microsoft/Swin-Transformer> and put
it at:

```
pretrained_weights/swin_base_patch4_window12_384_22k.pth
```

If you store the assets elsewhere, override the defaults with
`--ck_bert`, `--bert_tokenizer` and `--pretrained_swin_weights`.

## Data preparation

### RRSIS-D

Expected under `--refer_data_root`:

```
<root>/rrsisd/refs(unc).p
<root>/rrsisd/instances.json
<root>/images/rrsisd/JPEGImages/
```

### RefSegRS

Expected under `--refer_data_root`:

```
<root>/images/
<root>/masks/
<root>/output_phrase_train.txt
<root>/output_phrase_val.txt
<root>/output_phrase_test.txt
```

## Training

Training is single-GPU. `--local_rank` is kept only as a logging guard; no
distributed process group is created.

`args.py` defaults to `--dataset refsegrs` and
`--refer_data_root E:/dataset/RefSegRS`; always pass your own paths.

### RRSIS-D

```bash
python train.py \
  --dataset rrsisd \
  --refer_data_root /path/to/RRSIS-D \
  --model lavt_one \
  --model_id FDG-VLfuse_RRSISD \
  --output-dir ./checkpoints/rrsisd \
  --epochs 40 \
  --lr 3e-5 \
  --batch-size 4 \
  --workers 4 \
  --img_size 480 \
  --window12 \
  --pretrained_swin_weights ./pretrained_weights/swin_base_patch4_window12_384_22k.pth \
  --ck_bert ./bert-base-uncased \
  --bert_tokenizer ./bert-base-uncased
```

### RefSegRS

```bash
python train.py \
  --dataset refsegrs \
  --refer_data_root /path/to/RefSegRS \
  --model lavt_one \
  --model_id FDG-VLfuse_RefSegRS \
  --output-dir ./checkpoints/refsegrs \
  --epochs 60 \
  --lr 5e-5 \
  --batch-size 4 \
  --workers 4 \
  --img_size 480 \
  --window12 \
  --pretrained_swin_weights ./pretrained_weights/swin_base_patch4_window12_384_22k.pth \
  --ck_bert ./bert-base-uncased \
  --bert_tokenizer ./bert-base-uncased
```

Checkpoints are written to `--output-dir`:

- `model_best_<model_id>.pth` — updated when the validation **overall IoU**
  improves
- `model_last_<model_id>.pth` — overwritten every epoch

### Weights & Biases

`train.py` initializes W&B (project `fdg-vlfuse`) at startup. Configure your
own credentials before running:

```bash
wandb login
# or
export WANDB_API_KEY=<your_key>       # Windows: set WANDB_API_KEY=<your_key>
```

To run without a W&B account, set `WANDB_MODE=offline` (no network) or remove
the `wandb.init(...)` call in `train.py`.

## Evaluation

```bash
python test.py \
  --dataset rrsisd \
  --refer_data_root /path/to/RRSIS-D \
  --split test \
  --model lavt_one \
  --img_size 480 \
  --window12 \
  --resume ./checkpoints/rrsisd/model_best_FDG-VLfuse_RRSISD.pth
```

The script reports Mean IoU, precision@{0.5,0.6,0.7,0.8,0.9} and overall IoU.

> Use the same architecture flags as during training. In particular, pass
> `--mha` only if it was used for training, and keep `--window12` consistent
> with the checkpoint.

## Qualitative results

`test_vis.py` runs the same evaluation and saves four images per sample:

```
experiments/<dataset>/test_vis_single/image_XXXX_raw.png
experiments/<dataset>/test_vis_single/image_XXXX_gt.png
experiments/<dataset>/test_vis_single/image_XXXX_pred.png
experiments/<dataset>/test_vis_single/image_XXXX_pred_overlay.png
```

`raw` is the denormalized input image, `gt` / `pred` are binary masks, and
`pred_overlay` is the prediction drawn in red over the input image.

```bash
python test_vis.py \
  --dataset refsegrs \
  --refer_data_root /path/to/RefSegRS \
  --split test \
  --model lavt_one \
  --img_size 480 \
  --window12 \
  --resume ./checkpoints/refsegrs/model_best_FDG-VLfuse_RefSegRS.pth
```

## Efficiency

```bash
python benchmark.py
```

Prints parameter count, FLOPs (MACs, thop) and FPS for a 480×480 input on
`cuda:0`. Model construction reads `./bert-base-uncased` by default.

## Notes

- Only `rrsisd` and `refsegrs` are wired into `train.py` / `test.py`; other
  dataset names raise an error.
- `--num_lsma` controls the number of LSMA blocks (default 1).
- Input text length is `--max_seq_length` (default 20) and input resolution is
  `--img_size` (default 480).

## Acknowledgements

We sincerely thank the authors of FIANet and RMSIN for open-sourcing their code,
which this project is built upon.
