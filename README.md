# ShiftGhostNet

**ShiftGhostNet: Parameter-Free Spatial Shifts and Lightweight Channel Gating for Efficient Ghost-Style Convolutional Networks**
Md. Joha Mondal, Md. Salfi Salehin, Anika Aziz Khandoker, Imtiaz Bin Alam, S M Abdullah Shafi
American International University-Bangladesh

A ghost module whose cheap operation is a fixed, parameter-free one-pixel shift (four directions) instead of a
depthwise convolution. Apart from the 3×3 stem, the network has no learned spatial filter.

```
x → [1×1 conv] → A (C/2 channels) → shift A (right/left/down/up, 1 group unmoved) → B
    concat [A, B] → ECA gate (3 weights) → [1×1 conv] → + shortcut → ReLU
```

## Results (paper, 30 epochs, shared recipe)

| Model | Params | MACs | CIFAR-100 top-1 (%) | Tiny-ImageNet top-1 (%) |
|---|---|---|---|---|
| ShiftGhostNet-S  | 0.18M | 8.3M   | 64.37 | 47.51 |
| ShiftGhostNet-M  | 0.39M | 19.3M  | 69.34 | 52.63 |
| ShiftGhostNet-L  | 0.68M | 32.2M  | 71.25 | 56.11 |
| ShiftGhostNet-L+ | 1.50M | 71.7M  | 73.25 | 59.60 |
| ShiftGhostNet-XL | 2.64M | 126.9M | 74.60 | 61.09 |

Mean over 3–5 seeds; parameters and MACs for CIFAR-100 (32×32 input).
Full tables, latency and statistics are in the paper.

## Install

```bash
pip install -r requirements.txt      # torch, torchvision, pillow
```

## 1. Use the model in your own code

`shiftghostnet.py` is a single file that needs only PyTorch. Copy it into your project.

```python
from shiftghostnet import shiftghostnet

model = shiftghostnet('l', num_classes=10)                    # sizes: 's', 'm', 'l', 'lp' (L+), 'xl'
model = shiftghostnet('m', num_classes=200, stem_stride=2)    # use stem_stride=2 for 64x64 images
model = shiftghostnet('l', num_classes=100, gate=False)       # faster variant without the channel gate
```

## 2. Use the trained model

`checkpoints/shiftghostnet_l_cifar100.pt` is ShiftGhostNet-L trained on CIFAR-100 (seed 0, 71.39% top-1).

```bash
python predict.py checkpoints/shiftghostnet_l_cifar100.pt my_photo.jpg
```

```python
from shiftghostnet import load_pretrained
model, meta = load_pretrained('checkpoints/shiftghostnet_l_cifar100.pt')   # meta: classes, mean, std, input_size
```

The model expects 32×32 RGB images normalised with `meta['mean']` and `meta['std']`.

## 3. Train

```bash
python train.py --data cifar100 --size l                 # paper setting (downloads CIFAR-100)
python train.py --data cifar10  --size m --epochs 50
python train.py --data cifar100 --evaluate checkpoints/shiftghostnet_l_cifar100.pt
```

**Your own dataset**: put images in one folder per class:

```
my_images/
  train/<class_name>/*.jpg
  val/<class_name>/*.jpg
```

```bash
python train.py --data folder --root my_images --img-size 64 --size m --out checkpoints/my_model.pt
python predict.py checkpoints/my_model.pt some_image.jpg
```

Images are resized to `--img-size` (32 → stem stride 1, larger → stem stride 2). The checkpoint stores the class
names and normalisation, so `predict.py` works on it directly.

Recipe (same as the paper): SGD Nesterov 0.9, batch 256, weight decay 5e-4, one-cycle LR (peak 0.2, 15% warm-up),
label smoothing 0.1, fp16 on GPU, random crop + horizontal flip. One 30-epoch CIFAR-100 run of ShiftGhostNet-L takes
about 6 minutes on a T4 in the paper's GPU-resident pipeline; with standard data loaders expect it to be slower.

## 4. Reproduce the paper (Kaggle)

All experiments in the paper were run on **Kaggle** (GPU T4 x2, Python 3.13, PyTorch 2.11) with
[`kaggle/ShiftGhostNet_kaggle.ipynb`](kaggle/ShiftGhostNet_kaggle.ipynb). The notebook is self-contained: its first
cell writes the full experiment library (models, baselines, training, latency protocol) and the report scripts, and
it saves the outputs of our final run (all 194 runs complete, tables, figures and statistics).

To run it yourself:

1. Kaggle → New Notebook → File → Import Notebook → `kaggle/ShiftGhostNet_kaggle.ipynb`.
2. Settings: Accelerator **GPU T4 x2**, Internet **On**.
3. Optional, for the ImageNet experiment: Add Input → the Kaggle dataset
   [ImageNet64x64](https://www.kaggle.com/datasets/j53t3r/imagenet64x64) (the official down-sampled ImageNet files
   `train_data_batch_1` … `train_data_batch_10` and `val_data`; the ImageNet terms of access apply). Without it that
   stage is skipped.
4. Save & Run All. The notebook is resumable: if Kaggle's 12-hour limit is reached, add the finished version as an
   input and run again. The full study needs about 50 GPU-hours (two sessions with the earlier runs imported).
5. Download `shiftghostnet_revision_bundle.zip` from the Output tab: all tables (LaTeX/CSV/Markdown), figures,
   `numbers.json`, the run manifest and raw latency timings.

The 194 runs were trained in three Kaggle sessions, each importing the finished runs of the previous one. The three
executed notebooks are in [`kaggle_runs/`](kaggle_runs/README.md) (111 + 75 + 8 runs), so every result can be traced
to the session that produced it. In the notebook,
ShiftGhostNet-L appears under its internal name `GS (shift + gate)`; it is identical to `shiftghostnet.py`
(outputs match exactly).

All run results (per-epoch logs, predictions, raw timings, run manifest) are archived at Zenodo: [doi:10.5281/zenodo.25626179](https://doi.org/10.5281/zenodo.25626179)

## Citation

```bibtex
@article{mondal2026shiftghostnet,
  title   = {ShiftGhostNet: Parameter-Free Spatial Shifts and Lightweight Channel Gating for Efficient Ghost-Style Convolutional Networks},
  author  = {Mondal, Md. Joha and Salehin, Md. Salfi and Khandoker, Anika Aziz and Alam, Imtiaz Bin and Shafi, S M Abdullah},
  journal = {Under review},
  year    = {2026}
}
```
