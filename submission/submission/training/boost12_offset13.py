"""Offline refinement of a 15x3 mirror student. No inference-time teacher or heads.

Run from the directory containing data/data.npy and data/label.npy. In a release,
put this file and the mirror train_state (mirror_init.pt) next to reproduce.py.
Run reproduce.py teach PRIVATE first, then boost12_offset13.py PRIVATE, then
reproduce.py export TARGET boost12_reproduction/offset13/offset13.pt.
"""
import copy, hashlib, json, math, os, random, sys, time
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
TAG = "offset13"
NTRAIN = 1280
SIDE = 128
SPAN = 4
CHUNK = 128
SEED = 15173


def paths():
    if (HERE/"reproduce.py").is_file() and (HERE/"models.py").is_file():
        import reproduce as api
        api.student = api.stretch(15)
        default_out = api.ROOT/TAG
        init = HERE/"mirror_init.pt"
        private = Path(sys.argv[1]).resolve()
        create = api.student
    else:
        import boost12_sprinttrain as api
        default_out, _ = api.folder(TAG)
        init = Path("outputs/slurm-1411921/sprinttrain/mirror.pt")
        private = api.H
        api.s.student = api.stretch(15)
        create = api.s.student
    out = Path(os.getenv("OFFSET13_OUT", str(default_out)))
    out.mkdir(parents=True, exist_ok=True)
    return api, create, out, Path(os.getenv("OFFSET13_INPUT", str(init))), private


def safe_save(value, path):
    tmp = path.with_name(path.name+".tmp."+str(os.getpid()))
    torch.save(value, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def far_target(net, x, hilbert):
    # The far branch only uses Hilbert features and enc1. Its output channels
    # are [value 64, offset 4x10, entropy 4, joint 64, valid 1] for each side.
    h = hilbert(x)
    b = net.backbone
    c = b.correspondence
    feat = c.far_context.features(c, h, b.enc1(h))
    assert feat.shape == (len(x), 346, SIDE, SIDE)
    f = feat.reshape(len(x), 2, 173, SIDE, SIDE)
    mu = f[:, :, 64:104].reshape(len(x), 2, 4, 10, SIDE, SIDE)[:, :, :, 8]
    # Preserve sign and individual heads, while reducing the influence of
    # extreme offsets. One unit before compression represents two pixels.
    disp = torch.asinh((SIDE-1)*mu/2).flatten(1, 2)
    confidence = (.25+.75*(1-f[:, :, 104:108].mean(2)).clamp(0, 1))*f[:, :, 172]
    z = torch.cat((disp*32, confidence*127), 1)
    return z.round().clamp(-127, 127).to(torch.int8), torch.isfinite(z).all()


@torch.no_grad()
def targets(api, out, private, x):
    src = api.ROOT/"source"
    recipe = json.loads((src/"recipe.json").read_text())
    recipe["model_order"] = ["far"]
    config = json.dumps(recipe, sort_keys=True)
    (out/"one_far.json").write_text(config)
    key = hashlib.sha256(b"offset-13-v1"+config.encode()+(src/"split.json").read_bytes()
                         +(src/"far_context.py").read_bytes()+(src/"internal_joint.py").read_bytes()
                         +x[:NTRAIN].cpu().contiguous().numpy().tobytes()).hexdigest()
    cache = Path(os.getenv("OFFSET13_CACHE", str(out/"cache")))/key[:16]
    cache.mkdir(parents=True, exist_ok=True)
    print("OFFSET_CACHE", cache, flush=True)
    # OFFSET13_CHUNKS=0:5 writes only the first five chunks. A later full
    # run using the same CACHE checks and reuses completed chunks.
    part = os.getenv("OFFSET13_CHUNKS", "")
    lo, hi = map(int, part.split(":")) if part else (0, NTRAIN//CHUNK)
    assert 0 <= lo < hi <= NTRAIN//CHUNK
    chunks = []
    net = None
    started = time.monotonic()
    for j in range(lo, hi):
        file = cache/f"{j:02}.pt"
        if file.is_file():
            obj = torch.load(file, map_location="cpu", weights_only=True)
            assert obj["key"] == key and obj["index"] == j
            block = obj["target"]
        else:
            if net is None:
                sys.path.insert(0, str(src))
                from teacher_api import ProbabilityTeacher
                from train_bn import hilbert_features
                net = ProbabilityTeacher(out/"one_far.json", private).models[0]
            parts = []
            checks = []
            for batch in x[j*CHUNK:(j+1)*CHUNK].split(16):
                views = []
                # Preserve the actual orientation of each trained teacher head.
                # A mirrored sample uses its own left/right heads, avoiding any
                # assumption that head k means the same on both sides.
                for view in (batch, -batch, batch.flip(-1), -batch.flip(-1)):
                    u, good = far_target(net, view, hilbert_features)
                    views.append(u)
                    checks.append(good)
                parts.append(torch.stack(views, 1))
            assert bool(torch.stack(checks).all()), "nonfinite teacher features"
            block = torch.cat(parts).cpu()
            safe_save(dict(key=key, index=j, target=block), file)
        assert block.shape == (CHUNK, 4, 10, SIDE, SIDE) and block.dtype == torch.int8
        assert not block[:, :, 8, :, :SPAN].any() and not block[:, :, 9, :, -SPAN:].any()
        assert block[:, :, 8:, :, SPAN:-SPAN].min() > 0
        if not part:
            chunks.append(block)
        print("OFFSET_CHUNK", j, round(time.monotonic()-started, 2), flush=True)
    del net
    torch.use_deterministic_algorithms(False)
    torch.cuda.empty_cache()
    return torch.cat(chunks).cuda() if not part else None


def crop(t, dy, dx):
    return F.pad(t, (3, 3, 3, 3))[:, :, 3+dy:131+dy, 3+dx:131+dx]


def offset_error(pred, target, valid, g):
    # Both the current trace and its displaced neighbour must survive cropping.
    left = F.pad(valid[:, :, :, :-SPAN], (SPAN, 0))
    right = F.pad(valid[:, :, :, SPAN:], (0, SPAN))
    reliable = torch.cat((left, right), 1)*valid*target[:, 8:]/127
    reliable = reliable*(.15+F.max_pool2d(g, 5, 1, 2))
    err = F.smooth_l1_loss(pred.float(), target[:, :8]/32, reduction="none", beta=.35)
    by_side = err.reshape(len(err), 2, 4, SIDE, SIDE).mean(2)
    return (by_side*reliable).sum()/reliable.sum().clamp_min(1)


def fit(api, create, out, init, data, offsets, epochs, strength):
    import models
    x, y, t, _ = data
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    n = create(1, True)
    n.load_state_dict(torch.load(init, map_location="cpu", weights_only=True)["train_state"])
    ema = copy.deepcopy(n).requires_grad_(False).eval()
    probe = nn.Sequential(nn.Conv2d(16, 16, 3, padding=1), nn.SiLU(), nn.Conv2d(16, 8, 1)).cuda()
    params = list(n.parameters())+list(probe.parameters())
    opt = torch.optim.AdamW([{"params": n.parameters()}, {"params": probe.parameters()}],
                            weight_decay=.0001)
    scaler = torch.amp.GradScaler("cuda")
    pack = torch.cat((x[:NTRAIN], y[:NTRAIN], t, torch.ones_like(t)), 1)
    path = out/(TAG+".pt")
    start = time.monotonic()
    log = []
    best = -1.
    for ep in range(1, epochs+1):
        rate = .5+.5*math.cos(math.pi*ep/epochs)
        opt.param_groups[0]["lr"] = .00022*min(ep/6, 1)*(.08+.92*rate)
        opt.param_groups[1]["lr"] = .0016*(.15+.85*rate)
        n.train()
        stats = torch.zeros(3, device=x.device)
        for ids in torch.randperm(NTRAIN, device=x.device).split(32):
            flip = rng.random() < .5
            dy, dx = rng.randint(-3, 3), rng.randint(-3, 3)
            v = pack[ids]
            bx, g, u, w = crop(v.flip(-1) if flip else v, dy, dx).split(1, 1)
            u = u.clamp(.00001, .99999)
            neg = torch.rand(len(ids), device=x.device) > .5
            bx = bx*torch.where(neg, -1., 1.)[:, None, None, None]
            bx = torch.cat((bx, bx[:16].flip(-1)), 0)
            if strength:
                view = neg.long()+2*int(flip)
                a = crop(offsets[ids, view].float(), dy, dx)
                b = crop(offsets[ids[:16], view[:16]^2].float(), dy, -dx)
                target = torch.cat((a, b))
            with torch.autocast("cuda", dtype=torch.float16):
                z, features = n(bx, True)
                if strength:
                    pred = probe(features["dec1.b"])
            del features
            z1, z2 = z[:32].float(), z[32:].float().flip(-1)
            base = .667*api.loss(z1, g, u, w)+.333*api.loss(z2, g[:16], u[:16], w[:16])
            near = w[:16]*(.02+F.max_pool2d(g[:16], 5, 1, 2))
            p1, p2 = (z1[:16]/1.6).sigmoid(), (z2/1.6).sigmoid()
            mirror = ((p1-p2)*(z1[:16]-z2)*near).sum()/near.sum().clamp_min(1)
            aux = base.new_zeros(())
            if strength:
                aux = offset_error(pred, target, torch.cat((w, w[:16].flip(-1))),
                                   torch.cat((g, g[:16].flip(-1))))
            obj = base+.90*mirror+strength*(.25+.75*rate)*aux
            opt.zero_grad(set_to_none=True)
            scaler.scale(obj).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(params, 5.)
            scaler.step(opt)
            scaler.update()
            with torch.no_grad():
                stats += torch.stack((base, mirror, aux))
                torch._foreach_lerp_(list(ema.parameters()), list(n.parameters()), .016)
        if ep%5 and ep != epochs:
            continue
        with torch.no_grad():
            models.refresh(ema, x[:NTRAIN])
            model = api.fold(ema, 1)
            pr = torch.cat([model(b) for b in x[1280:1440].split(32)]).sigmoid()
            assert torch.isfinite(pr).all() and torch.isfinite(stats).all()
            cal = api.score(pr, y[1280:1440])
            if cal[0] > best:
                best = cal[0]
                safe_save(dict(folded=api.state(model), train_state=api.state(ema),
                               epoch=ep, name=TAG, channels=1, mode="long", height=15,
                               parameters=sum(j.numel() for j in model.parameters()),
                               cal=cal, seed=SEED, epochs=epochs, strength=strength), path)
            log.append(dict(epoch=ep, cal=cal, losses=(stats/40).tolist(),
                            seconds=round(time.monotonic()-start, 2)))
            print("OFFSET", log[-1], "best", best, flush=True)
    with torch.no_grad():
        chosen = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(chosen["folded"])
        prob = torch.cat([model(a) for a in x[1280:].split(32)]).sigmoid()
        truth = y[1280:] > .5
        cut = chosen["cal"][1]
        mask = prob[160:] > cut
        a = truth[160:]
        report = dict(log=log, selected=chosen["epoch"], cal=chosen["cal"],
                      audit=float(2*(a & mask).sum()/(a.sum()+mask.sum())),
                      development=api.score(prob, y[1280:]), strength=strength,
                      initial_sha256=hashlib.sha256(init.read_bytes()).hexdigest())
        (out/(TAG+".json")).write_text(json.dumps(report, indent=2))
        print("CHECK320", TAG, report["development"], "audit", report["audit"],
              "epoch", chosen["epoch"], "path", path, flush=True)


if __name__ == "__main__":
    cfg, creator, target_dir, warm, weights = paths()
    num_epochs = int(os.getenv("OFFSET13_EPOCHS", "40"))
    lam = float(os.getenv("OFFSET13_STRENGTH", ".16"))
    assert num_epochs > 0 and math.isfinite(lam) and lam >= 0
    chunks_only = bool(os.getenv("OFFSET13_CHUNKS"))
    if not chunks_only:
        assert warm.is_file(), warm
    data = cfg.inputs()
    target = targets(cfg, target_dir, weights, data[0]) if lam or chunks_only else None
    if not chunks_only:
        fit(cfg, creator, target_dir, warm, data, target, num_epochs, lam)
