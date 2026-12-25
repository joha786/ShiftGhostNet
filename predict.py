"""Classify images with a trained ShiftGhostNet checkpoint.

    python predict.py checkpoints/shiftghostnet_l_cifar100.pt photo1.jpg photo2.png
"""
import sys
import torch
from PIL import Image
import torchvision.transforms as T
from shiftghostnet import load_pretrained


def main():
    if len(sys.argv) < 3: sys.exit(__doc__)
    model, meta = load_pretrained(sys.argv[1])
    S = meta['input_size']
    tf = T.Compose([T.Resize((S, S)), T.ToTensor(), T.Normalize(meta['mean'], meta['std'])])
    for path in sys.argv[2:]:
        x = tf(Image.open(path).convert('RGB')).unsqueeze(0)
        with torch.no_grad():
            p = model(x).softmax(1)[0]
        top = p.topk(min(5, len(p)))
        print(path + ':  ' + ',  '.join(f'{meta["classes"][i]} {v * 100:.1f}%' for v, i in zip(top.values.tolist(), top.indices.tolist())))


if __name__ == '__main__':
    main()
