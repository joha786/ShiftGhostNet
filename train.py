"""Train or evaluate ShiftGhostNet with the paper's recipe.

Examples
  python train.py --data cifar100 --size l                     # paper setting: ShiftGhostNet-L on CIFAR-100, 30 epochs
  python train.py --data cifar10 --size s --epochs 50
  python train.py --data folder --root my_images --img-size 64 --size m
        (my_images/train/<class>/*.jpg and my_images/val/<class>/*.jpg)
  python train.py --data cifar100 --evaluate checkpoints/shiftghostnet_l_cifar100.pt

Recipe (paper): SGD Nesterov 0.9, batch 256, weight decay 5e-4, one-cycle LR peak 0.2 with 15% warm-up,
label smoothing 0.1, fp16 on GPU, random crop (pad S/8) + horizontal flip, final-epoch weights.
"""
import argparse, json, os, time
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision.transforms as T
import torchvision.datasets as D
from shiftghostnet import shiftghostnet

STATS = {'cifar100': ([0.5071, 0.4865, 0.4409], [0.2673, 0.2564, 0.2762]),
         'cifar10': ([0.4914, 0.4822, 0.4465], [0.2470, 0.2435, 0.2616])}


def folder_stats(root, size, n=5000):
    ds = D.ImageFolder(root, T.Compose([T.Resize((size, size)), T.ToTensor()]))
    idx = torch.randperm(len(ds), generator=torch.Generator().manual_seed(0))[:n]
    x = torch.stack([ds[i][0] for i in idx])
    return x.mean((0, 2, 3)).tolist(), x.std((0, 2, 3)).tolist()


def datasets(a):
    if a.data in STATS:
        S = 32; mean, std = STATS[a.data]
        C = D.CIFAR100 if a.data == 'cifar100' else D.CIFAR10
        norm = [T.ToTensor(), T.Normalize(mean, std)]
        tr = C(a.root, train=True, download=True, transform=T.Compose([T.RandomCrop(S, padding=S // 8), T.RandomHorizontalFlip()] + norm))
        te = C(a.root, train=False, download=True, transform=T.Compose(norm))
        return tr, te, S, mean, std, tr.classes
    S = a.img_size; mean, std = folder_stats(os.path.join(a.root, 'train'), S)
    base = [T.Resize((S, S))]; norm = [T.ToTensor(), T.Normalize(mean, std)]
    tr = D.ImageFolder(os.path.join(a.root, 'train'), T.Compose(base + [T.RandomCrop(S, padding=S // 8), T.RandomHorizontalFlip()] + norm))
    te = D.ImageFolder(os.path.join(a.root, 'val'), T.Compose(base + norm))
    assert tr.classes == te.classes, 'train/ and val/ must contain the same class folders'
    return tr, te, S, mean, std, tr.classes


@torch.no_grad()
def evaluate(model, loader, dev):
    model.eval(); c1 = c5 = n = 0
    for x, y in loader:
        x, y = x.to(dev), y.to(dev); top = model(x).topk(min(5, model.fc.out_features), 1).indices
        c1 += (top[:, 0] == y).sum().item(); c5 += (top == y[:, None]).any(1).sum().item(); n += len(y)
    return 100 * c1 / n, 100 * c5 / n


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='cifar100', choices=['cifar100', 'cifar10', 'folder'])
    p.add_argument('--root', default='./data'); p.add_argument('--img-size', type=int, default=64)
    p.add_argument('--size', default='l', choices=['s', 'm', 'l', 'lp', 'xl'])
    p.add_argument('--no-gate', action='store_true', help='faster variant without the channel gate')
    p.add_argument('--epochs', type=int, default=30); p.add_argument('--bs', type=int, default=256)
    p.add_argument('--lr', type=float, default=0.2); p.add_argument('--wd', type=float, default=5e-4)
    p.add_argument('--seed', type=int, default=0); p.add_argument('--workers', type=int, default=4)
    p.add_argument('--out', default='checkpoints/my_shiftghostnet.pt')
    p.add_argument('--evaluate', default=None, help='checkpoint to evaluate on the test set (no training)')
    a = p.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'; torch.manual_seed(a.seed)
    tr, te, S, mean, std, classes = datasets(a)
    te_l = DataLoader(te, 512, num_workers=a.workers)
    if a.evaluate:
        from shiftghostnet import load_pretrained
        model, meta = load_pretrained(a.evaluate); model.to(dev)
        print(f'{a.evaluate}: top-1 {evaluate(model, te_l, dev)[0]:.2f}%  top-5 {evaluate(model, te_l, dev)[1]:.2f}%'); return
    tr_l = DataLoader(tr, a.bs, shuffle=True, drop_last=True, num_workers=a.workers, pin_memory=dev == 'cuda', persistent_workers=a.workers > 0)
    model = shiftghostnet(a.size, len(classes), stem_stride=1 if S <= 32 else 2, gate=not a.no_gate).to(dev)
    print(f'ShiftGhostNet-{a.size.upper()} | {len(classes)} classes | {S}x{S} | {sum(q.numel() for q in model.parameters()) / 1e6:.2f}M params | {dev}')
    opt = torch.optim.SGD(model.parameters(), a.lr, momentum=0.9, weight_decay=a.wd, nesterov=True)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * len(tr_l), pct_start=0.15)
    amp = dev == 'cuda'; scaler = torch.amp.GradScaler('cuda', enabled=amp)
    for ep in range(1, a.epochs + 1):
        model.train(); t0 = time.time(); tot = 0.0
        for x, y in tr_l:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
                loss = F.cross_entropy(model(x), y, label_smoothing=0.1)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
            tot += loss.item()
        msg = f'epoch {ep:3d}/{a.epochs}  loss {tot / len(tr_l):.3f}  {time.time() - t0:.0f}s'
        if ep == a.epochs or ep % 5 == 0:
            msg += '  test top-1 {:.2f}%'.format(evaluate(model, te_l, dev)[0])   # monitoring only; the final epoch is reported
        print(msg, flush=True)
    t1, t5 = evaluate(model, te_l, dev)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    torch.save(dict(config=model.config, state_dict=model.state_dict(), dataset=a.data, input_size=S, mean=mean, std=std,
                    classes=classes, top1=round(t1, 2), epochs=a.epochs, seed=a.seed), a.out)
    print(f'final: top-1 {t1:.2f}%  top-5 {t5:.2f}%  -> saved {a.out}')


if __name__ == '__main__':
    main()
