"""ShiftGhostNet: Parameter-Free Spatial Shifts and Lightweight Channel Gating for Efficient Ghost-Style Convolutional Networks.

Single-file model definition (needs only PyTorch).

    from shiftghostnet import shiftghostnet_l, load_pretrained
    model = shiftghostnet_l(num_classes=100)                         # new model, random weights
    model, meta = load_pretrained('checkpoints/shiftghostnet_l_cifar100.pt')   # trained CIFAR-100 model

Sizes (width multiplier): S 0.5, M 0.75, L 1.0, L+ 1.5, XL 2.0.
Use stem_stride=1 for 32x32 inputs and stem_stride=2 for 64x64 inputs (as in the paper).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ['ShiftGhostNet', 'GhostShiftBlock', 'shift4', 'shiftghostnet', 'shiftghostnet_s', 'shiftghostnet_m',
           'shiftghostnet_l', 'shiftghostnet_lp', 'shiftghostnet_xl', 'load_pretrained', 'WIDTHS']

WIDTHS = {'s': 0.5, 'm': 0.75, 'l': 1.0, 'lp': 1.5, 'xl': 2.0}


def shift4(x, n_dirs=4, div=5):
    """Fixed, parameter-free shift. Channels are split into groups of g = C // div; group k (k < n_dirs) moves one
    pixel right, left, down or up (zero fill at the border); the remaining channels stay in place."""
    H, W = x.shape[2], x.shape[3]
    g = max(1, x.shape[1] // div)
    xp = F.pad(x, (1, 1, 1, 1))
    parts = []
    if n_dirs >= 1: parts.append(xp[:, :g, 1:H + 1, 0:W])                # right
    if n_dirs >= 2: parts.append(xp[:, g:2 * g, 1:H + 1, 2:W + 2])       # left
    if n_dirs >= 3: parts.append(xp[:, 2 * g:3 * g, 0:H, 1:W + 1])       # down
    if n_dirs >= 4: parts.append(xp[:, 3 * g:4 * g, 2:H + 2, 1:W + 1])   # up
    parts.append(xp[:, n_dirs * g:, 1:H + 1, 1:W + 1])                   # unshifted
    return torch.cat(parts, 1)


class ECA(nn.Module):
    """Channel gate with three learned weights: global average pool, 1-D conv (k=3) over channels, sigmoid."""
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(1, 1, 3, padding=1, bias=False)

    def forward(self, x):
        w = x.mean((2, 3)).unsqueeze(1)
        return x * torch.sigmoid(self.conv(w)).squeeze(1)[:, :, None, None]


class GhostShiftBlock(nn.Module):
    """Ghost-Shift block: 1x1 conv -> half the channels (A); shift(A) -> other half (B); concat; ECA gate;
    1x1 mix; residual. Stride 2 uses 2x2 average pooling. `gate=False` gives the faster no-gate variant."""
    def __init__(self, cin, cout, stride=1, gate=True):
        super().__init__()
        half = cout // 2
        self.pool = nn.AvgPool2d(2) if stride == 2 else nn.Identity()
        self.primary = nn.Sequential(nn.Conv2d(cin, half, 1, bias=False), nn.BatchNorm2d(half), nn.ReLU(True))
        self.cheap = nn.Sequential(nn.BatchNorm2d(half), nn.ReLU(True))
        self.gate = ECA() if gate else nn.Identity()
        self.mix = nn.Sequential(nn.Conv2d(cout, cout, 1, bias=False), nn.BatchNorm2d(cout))
        self.short = nn.Identity() if (stride == 1 and cin == cout) else nn.Sequential(
            nn.AvgPool2d(2) if stride == 2 else nn.Identity(), nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        a = self.primary(self.pool(x))
        b = self.cheap(shift4(a))
        return F.relu(self.mix(self.gate(torch.cat([a, b], 1))) + self.short(x))


def _div8(c):
    return max(8, int(c + 4) // 8 * 8)


class ShiftGhostNet(nn.Module):
    """3x3 stem + 8 Ghost-Shift blocks (widths 48, 48, 96, 96, 192, 192, 384, 384 times `width`) + linear head."""
    STAGES = [(48, 1), (48, 1), (96, 2), (96, 1), (192, 2), (192, 1), (384, 2), (384, 1)]

    def __init__(self, num_classes=100, width=1.0, stem_stride=1, gate=True):
        super().__init__()
        c = _div8(32 * width)
        layers = [nn.Conv2d(3, c, 3, stride=stem_stride, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(True)]
        for co, st in self.STAGES:
            co = _div8(co * width)
            layers.append(GhostShiftBlock(c, co, st, gate))
            c = co
        self.f = nn.Sequential(*layers)     # attribute names match the released checkpoints
        self.fc = nn.Linear(c, num_classes)
        self.config = dict(num_classes=num_classes, width=width, stem_stride=stem_stride, gate=gate)

    def forward_features(self, x):
        return self.f(x).mean((2, 3))

    def forward(self, x):
        return self.fc(self.forward_features(x))


def shiftghostnet(size='l', num_classes=100, stem_stride=1, gate=True):
    return ShiftGhostNet(num_classes, WIDTHS[size.lower().replace('+', 'p')], stem_stride, gate)


def shiftghostnet_s(num_classes=100, stem_stride=1, gate=True):  return shiftghostnet('s', num_classes, stem_stride, gate)
def shiftghostnet_m(num_classes=100, stem_stride=1, gate=True):  return shiftghostnet('m', num_classes, stem_stride, gate)
def shiftghostnet_l(num_classes=100, stem_stride=1, gate=True):  return shiftghostnet('l', num_classes, stem_stride, gate)
def shiftghostnet_lp(num_classes=100, stem_stride=1, gate=True): return shiftghostnet('lp', num_classes, stem_stride, gate)
def shiftghostnet_xl(num_classes=100, stem_stride=1, gate=True): return shiftghostnet('xl', num_classes, stem_stride, gate)


def load_pretrained(path, map_location='cpu'):
    """Load a checkpoint saved by train.py (or a released one). Returns (model in eval mode, metadata dict)."""
    ck = torch.load(path, map_location=map_location, weights_only=False)
    model = ShiftGhostNet(**ck['config'])
    model.load_state_dict(ck['state_dict'])
    return model.eval(), {k: v for k, v in ck.items() if k != 'state_dict'}


if __name__ == '__main__':
    for size in WIDTHS:
        m = shiftghostnet(size, 100)
        n = sum(p.numel() for p in m.parameters())
        y = m(torch.randn(2, 3, 32, 32))
        print(f'ShiftGhostNet-{size.upper().replace("P", "+"):3s}  params {n / 1e6:.2f}M  output {tuple(y.shape)}')
