"""Screen the image-classification training-trick catalogue on the fault-segmentation UNet.

Base recipe = current champion (BN + bridge dilation 2 + aux head + focal/BCE + soft dice
+ AdamW/cosine + heavy geometric aug + train-refreshed BN statistics, folded before eval).
Each arm adds exactly one trick, everything else identical, same seed, same budget.

Selection uses dice@0.50 on 1280:1440; 1440:1600 is reported as a current-round audit.
Only official data under data/ is used; no peer weights, no downloads.
"""
import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def block(a, b, bn=False, dilation=1):
    layers = []
    for i in range(2):
        layers.append(nn.Conv2d(a if i == 0 else b, b, 3, padding=dilation, dilation=dilation))
        if bn:
            layers.append(nn.BatchNorm2d(b))
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class Net(nn.Module):
    def __init__(self, bn=False, dilation=1, aux=False, width=16):
        super().__init__()
        self.aux = aux
        w = width
        self.enc1 = block(1, w, bn)
        self.enc2 = block(w, 2 * w, bn)
        self.enc3 = block(2 * w, 4 * w, bn)
        self.bridge = block(4 * w, 8 * w, bn, dilation)
        self.dec3 = block(12 * w, 4 * w, bn)
        self.dec2 = block(6 * w, 2 * w, bn)
        self.dec1 = block(3 * w, w, bn)
        self.head = nn.Conv2d(w, 1, 1)
        if aux:
            self.aux3 = nn.Conv2d(4 * w, 1, 1)
            self.aux2 = nn.Conv2d(2 * w, 1, 1)

    def forward(self, x, aux=False):
        a = self.enc1(x)
        b = self.enc2(F.max_pool2d(a, 2))
        c = self.enc3(F.max_pool2d(b, 2))
        d = self.bridge(F.max_pool2d(c, 2))
        e = self.dec3(torch.cat((F.interpolate(d, scale_factor=2.0), c), 1))
        f = self.dec2(torch.cat((F.interpolate(e, scale_factor=2.0), b), 1))
        out = self.head(self.dec1(torch.cat((F.interpolate(f, scale_factor=2.0), a), 1)))
        return (out, [self.aux3(e), self.aux2(f)]) if aux and self.aux else out


@torch.no_grad()
def fold(model):
    state = {}
    for name in ('enc1', 'enc2', 'enc3', 'bridge', 'dec3', 'dec2', 'dec1'):
        module = getattr(model, name)
        for ci, bi, ti in ((0, 1, 0), (3, 4, 2)):
            conv, bn = module[ci], module[bi]
            scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
            state[f'{name}.{ti}.weight'] = (conv.weight * scale[:, None, None, None]).detach().clone()
            state[f'{name}.{ti}.bias'] = ((conv.bias - bn.running_mean) * scale + bn.bias).detach().clone()
    for key in ('weight', 'bias'):
        state['head.' + key] = getattr(model.head, key).detach().clone()
    return state


def loss(logits, y, focal=True):
    logits = logits.float()
    p = logits.sigmoid()
    b = F.binary_cross_entropy_with_logits(logits, y, reduction='none')
    data = b.mean()
    if focal:
        pt = torch.where(y > .5, p, 1 - p)
        data = .5 * data + .5 * (b * (1 - pt).square()).mean()
    return data + 1.5 * (1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1))


@torch.inference_mode()
def evaluate(model, x, y, tta=False, thresholds=(0.4, 0.5, 0.6)):
    model.eval()
    counts = {t: torch.zeros(3, device='cuda', dtype=torch.int64) for t in thresholds}
    for i in range(0, len(x), 32):
        logits = model(x[i:i + 32]).float()
        if tta:
            logits = .5 * (logits + model(x[i:i + 32].flip(-1)).float().flip(-1))
        truth = y[i:i + 32].bool()
        for t in thresholds:
            pred = logits > math.log(t / (1 - t))
            counts[t] += torch.stack(((pred & truth).sum(), (pred & ~truth).sum(), (~pred & truth).sum()))
    out = {}
    for t in thresholds:
        tp, fp, fn = counts[t].cpu().tolist()
        out[f'{t:.2f}'] = dict(dice=2 * tp / max(2 * tp + fp + fn, 1), tp=tp, fp=fp, fn=fn,
                               precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1))
    return out


@torch.no_grad()
def refresh(model, x):
    saved = []
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            saved.append((m, m.running_mean.clone(), m.running_var.clone(),
                          m.num_batches_tracked.clone(), m.momentum))
            m.reset_running_stats()
            m.momentum = None
    model.train()
    for i in range(0, 1280, 32):
        model(x[i:i + 32])
    model.eval()
    return saved


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def beta(alpha, generator):
    u = torch.rand(1, generator=generator, device='cuda').item()
    v = torch.rand(1, generator=generator, device='cuda').item()
    return (u ** (1 / alpha)) / (u ** (1 / alpha) + v ** (1 / alpha))


def build_specs():
    base = dict(epochs=None, augment=True, focal=True, aux=True, dilation=2, refresh=True,
                width=16, mixup=0., cutout=0., smoothing=0., ema=0., warmup=0)
    specs = []
    for name, extra in [
        ('control', {}),
        ('mixup', dict(mixup=0.2)),
        ('cutout', dict(cutout=0.5)),
        ('smoothing', dict(smoothing=0.1)),
        ('ema', dict(ema=0.999)),
        ('width24', dict(width=24)),
        ('width32', dict(width=32)),
        ('warmup', dict(warmup=5)),
        ('mixup_smooth', dict(mixup=0.2, smoothing=0.06)),
    ]:
        spec = dict(base, name=name)
        spec.update(extra)
        specs.append(spec)
    return specs


def run_arm(spec, output, x, y, epochs, seed):
    folder = output / spec['name']
    folder.mkdir(parents=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    aug_rng = torch.Generator(device='cuda').manual_seed(seed + 7)
    model = Net(True, spec['dilation'], spec['aux'], spec['width']).cuda()
    folded = Net(False, spec['dilation'], False, spec['width']).cuda()
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.00005)
    scaler = torch.amp.GradScaler('cuda')
    ema_state = None
    if spec['ema']:
        ema_state = {k: v.detach().clone().float() for k, v in model.state_dict().items()
                     if v.dtype.is_floating_point}
        ema_model = Net(True, spec['dilation'], spec['aux'], spec['width']).cuda()
    best, record, history, curve = -1., None, [], []
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(1280, device='cuda')
        epoch_start = time.perf_counter()
        total = 0.
        lr_scale = 1.
        if spec['warmup'] and epoch <= spec['warmup']:
            lr_scale = epoch / (spec['warmup'] + 1)
            for group in optimizer.param_groups:
                group['lr'] = .001 * lr_scale
        elif spec['warmup'] and epoch == spec['warmup'] + 1:
            for group in optimizer.param_groups:
                group['lr'] = .001
        for i in range(0, 1280, 32):
            idx = order[i:i + 32]
            bx, by = x[idx], y[idx]
            if torch.rand(1, generator=aug_rng, device='cuda').item() < .5:
                bx, by = bx.flip(-1), by.flip(-1)
            if torch.rand(1, generator=aug_rng, device='cuda').item() < .5:
                bx, by = bx.flip(-2), by.flip(-2)
            if spec['augment']:
                angle = (torch.rand(len(bx), device='cuda', generator=aug_rng) * 2 - 1) * .2
                scale = .85 + .3 * torch.rand(len(bx), device='cuda', generator=aug_rng)
                theta = torch.zeros(len(bx), 2, 3, device='cuda')
                theta[:, 0, 0] = theta[:, 1, 1] = angle.cos() * scale
                theta[:, 0, 1] = -angle.sin() * scale
                theta[:, 1, 0] = angle.sin() * scale
                theta[:, :, 2] = (torch.rand(len(bx), 2, device='cuda', generator=aug_rng) * 2 - 1) * .1
                grid = F.affine_grid(theta, bx.shape, align_corners=False)
                bx = F.grid_sample(bx, grid, align_corners=False)
                by = F.grid_sample(by, grid, mode='nearest', align_corners=False)
                noise = .02 * torch.rand(1, generator=aug_rng, device='cuda').item()
                bx = bx + torch.randn(bx.shape, device=bx.device, dtype=bx.dtype,
                                      generator=aug_rng) * noise
            if spec['cutout'] and torch.rand(1, generator=aug_rng, device='cuda').item() < spec['cutout']:
                h = int(torch.randint(16, 40, (1,), generator=aug_rng, device='cuda').item())
                w = int(torch.randint(16, 40, (1,), generator=aug_rng, device='cuda').item())
                top = int(torch.randint(0, 128 - h, (1,), generator=aug_rng, device='cuda').item())
                left = int(torch.randint(0, 128 - w, (1,), generator=aug_rng, device='cuda').item())
                bx[:, :, top:top + h, left:left + w] = 0.
            if spec['smoothing']:
                by = by * (1 - spec['smoothing']) + spec['smoothing'] / 2
            if spec['mixup'] and torch.rand(1, generator=aug_rng, device='cuda').item() < .5:
                lam = beta(spec['mixup'], aug_rng)
                perm = torch.randperm(len(bx), device='cuda')
                bx = lam * bx + (1 - lam) * bx[perm]
                by = lam * by + (1 - lam) * by[perm]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.float16):
                result = model(bx, aux=spec['aux'])
            logits, aux = result if spec['aux'] else (result, [])
            objective = loss(logits, by, spec['focal'])
            for a in aux:
                target = F.adaptive_max_pool2d(by, a.shape[-2:])
                a = a.float()
                ap = a.sigmoid()
                objective = objective + .25 * (F.binary_cross_entropy_with_logits(a, target)
                                               + 1 - (2 * (ap * target).sum() + 1) / (ap.sum() + target.sum() + 1))
            if not torch.isfinite(objective):
                raise RuntimeError('nonfinite loss')
            scaler.scale(objective).backward()
            scaler.step(optimizer)
            scaler.update()
            if ema_state is not None:
                with torch.no_grad():
                    for key, value in model.state_dict().items():
                        if key in ema_state:
                            ema_state[key].mul_(spec['ema']).add_(value.detach().float(), alpha=1 - spec['ema'])
            total += float(objective.detach())
        if not spec['warmup']:
            scheduler.step()
        elif epoch > spec['warmup']:
            scheduler.step()
        if ema_state is not None and epoch % 5 == 0:
            current = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict({k: (ema_state[k] if k in ema_state else v) for k, v in current.items()})
        if epoch == 1 or epoch % 5 == 0:
            statistics = 'train_refresh' if (spec['refresh'] and epoch % 20 == 0) else 'augmented'
            saved = refresh(model, x) if statistics == 'train_refresh' else []
            model.eval()
            folded.load_state_dict(fold(model))
            folded.eval()
            with torch.inference_mode():
                a, b = model(x[1280:1282]), folded(x[1280:1282])
                torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-3)
                error = float((a - b).abs().max())
            metrics = evaluate(folded, x[1280:1440], y[1280:1440])
            row = dict(epoch=epoch, statistics=statistics, fold_max_abs=error, loss=total / 40,
                       calibration=metrics, seconds=time.perf_counter() - epoch_start)
            curve.append(row)
            if metrics['0.50']['dice'] > best:
                best = metrics['0.50']['dice']
                record = dict(epoch=epoch, statistics=statistics, calibration=metrics, fold_max_abs=error)
                torch.save(dict(model={k: v.detach().cpu() for k, v in folded.state_dict().items()},
                                unfolded={k: v.detach().cpu() for k, v in model.state_dict().items()},
                                training=dict(spec=dict(spec), **record)), folder / 'best.pt')
                write(folder / 'best.json', dict(spec=dict(spec), **record))
            history.append(row)
            write(folder / 'history.json', curve)
            print(f"ARM={spec['name']} EPOCH={epoch} DICE={metrics['0.50']['dice']:.6f} "
                  f"BEST={best:.6f} STATS={statistics} SECONDS={row['seconds']:.2f}", flush=True)
            for m, mean, var, n, momentum in saved:
                m.running_mean.copy_(mean)
                m.running_var.copy_(var)
                m.num_batches_tracked.copy_(n)
                m.momentum = momentum
        if ema_state is not None and epoch % 5 == 0:
            model.load_state_dict(current)
    state = torch.load(folder / 'best.pt', map_location='cpu', weights_only=False)
    folded.load_state_dict(state['model'])
    folded.eval()
    out = dict(spec=dict(spec, epochs=epochs), selected=state['training'])
    out['audit'] = evaluate(folded, x[1440:], y[1440:])
    out['all320'] = evaluate(folded, x[1280:], y[1280:])
    out['all320_tta'] = evaluate(folded, x[1280:], y[1280:], tta=True)
    out['audit_tta'] = evaluate(folded, x[1440:], y[1440:], tta=True)
    out['seconds'] = time.perf_counter() - started
    out['parameters'] = sum(t.numel() for t in state['model'].values())
    out['checkpoint'] = str(folder / 'best.pt')
    write(folder / 'results.json', out)
    print('ARM_COMPLETED', json.dumps(dict(name=spec['name'],
          cal=out['selected']['calibration']['0.50']['dice'],
          audit=out['audit']['0.50']['dice'], all320=out['all320']['0.50']['dice'],
          all320_tta=out['all320_tta']['0.50']['dice'],
          audit_tta=out['audit_tta']['0.50']['dice'], epoch=out['selected']['epoch'],
          seconds=out['seconds'], parameters=out['parameters'])), flush=True)
    del model, folded, optimizer, scheduler
    torch.cuda.empty_cache()
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--seed', type=int, default=20261216)
    parser.add_argument('--arms', default='all')
    args = parser.parse_args()
    assert Path.cwd().resolve() == Path('[REMOTE_WORK_ROOT]')
    assert torch.cuda.is_available() and __import__('os').environ.get('SLURM_JOB_ID')
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    raw = np.array(np.load('data/data.npy', mmap_mode='r')[:1600], dtype=np.float64)
    mean = raw.mean((1, 2), keepdims=True)
    std = raw.std((1, 2), keepdims=True)
    raw -= mean
    np.divide(raw, std, out=raw, where=std != 0)
    x = torch.from_numpy(raw.astype(np.float32)[:, None]).cuda()
    del raw
    y = torch.from_numpy(np.array(np.load('data/label.npy', mmap_mode='r')[:1600],
                                  dtype=np.float32)[:, None]).cuda()
    specs = build_specs()
    if args.arms != 'all':
        wanted = args.arms.split(',')
        specs = [s for s in specs if s['name'] in wanted]
    write(args.output / 'protocol.json', dict(epochs=args.epochs, seed=args.seed,
          train=[0, 1280], calibration=[1280, 1440], audit=[1440, 1600],
          selection='dice@0.50 on calibration, evaluated every 5 epochs, BN refreshed every 20',
          source='trick catalogue screening, official data only', specs=specs))
    summaries = []
    for spec in specs:
        summaries.append(run_arm(spec, args.output, x, y, args.epochs, args.seed))
        write(args.output / 'summary.json', summaries)
    print('TRICKS_SCREEN=passed', flush=True)


if __name__ == '__main__':
    main()
