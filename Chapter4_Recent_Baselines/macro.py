"""Chapter 4 oracle-condition extensions. Same action loss and 55-D contract as Table 4.1."""
from pathlib import Path
import os, sys, json, hashlib, copy, time
import torch, numpy as np, pandas as pd
from torch import nn
from torch.nn import functional as F
from scipy.linalg import solve_toeplitz
from scipy.signal import lfilter
from field import HNF

root = Path(__file__).resolve().parent
assert root.name == "Chapter4_Recent_Baselines"
R = Path(os.environ.get("PAPER_ROOT", root.parent))
sys.path.insert(0, str(root.parent))
from src_clean.data.dataset import SENS3MultimodalDataset
from src_clean.models.codec_base import action_reconstruction_loss

D = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(2)
if D.type == "cuda":
    torch.cuda.set_per_process_memory_fraction(0.21)
out = root / "Macro"
length = {"press": 4096, "tap": 3000, "slide": 5000}
low = {"press": [0, 2], "tap": [0], "slide": [0, 1]}
models = ["HNF-ext", "DFT-ext", "AR-ext"]


def save(obj, file):
    t = file.with_suffix(".tmp")
    torch.save(obj, t)
    os.replace(t, file)


def load(file):
    return torch.load(file, map_location=D, weights_only=False)


def get(f, split):
    sub = f"experiment1_material_cv_35_5_10_final/fold_{f}"
    b = R / "workspace/data" / sub
    ds = SENS3MultimodalDataset(
        b / "manifest.csv",
        R / "workspace/data/vibration",
        b
        / "preprocessing/normalization/normalization_stats_vibration_v2_train_only.json",
        split=split,
    )
    labels = pd.read_csv(
        R
        / "workspace/runs"
        / sub
        / "semantics"
        / f"{split}_haptic_semantic_manifest_v1.csv"
    ).set_index("sample_id")
    assert set(ds.data.sample_id) == set(labels.index)
    data = {a: [] for a in length}
    for k in range(len(ds)):
        x = ds[k]
        row = labels.loc[x["sample_id"]]
        sem = torch.tensor(json.loads(row.observable_semantic_vector_10d_json)).float()
        mask = torch.tensor(json.loads(row.observable_semantic_mask_10d_json)).float()
        c = torch.cat(
            [
                sem,
                mask,
                F.one_hot(x["action_id"], 3).float(),
                x["control"],
                x["control_mask"],
            ]
        )
        assert (
            c.shape == (55,)
            and torch.isfinite(c).all()
            and (sem * (1 - mask)).abs().max() == 0
        )
        data[x["modality"]].append((c, x["signal"]))
    return {a: tuple(torch.stack(q).to(D) for q in zip(*v)) for a, v in data.items()}


class Net(nn.Module):
    def __init__(self, kind, a):
        super().__init__()
        self.kind = kind
        self.a = a
        if kind == "field":
            self.h = HNF(32, 5, 48, 0.05)
            self.h.image_encoder = nn.Linear(55, 32)
        else:
            size = {"mech": 256 * len(low[a]), "dft": 3 * (length[a] // 1000) * 501}[
                kind
            ]
            self.net = nn.Sequential(
                nn.Linear(55, 128),
                nn.SiLU(),
                nn.Linear(128, 128),
                nn.SiLU(),
                nn.Linear(128, size),
            )

    def forward(self, c):
        l = length[self.a]
        b = len(c)
        if self.kind == "mech":
            return F.interpolate(
                self.net(c).reshape(b, -1, 256),
                size=l,
                mode="linear",
                align_corners=False,
            )
        if self.kind == "dft":
            amp = F.softplus(self.net(c).reshape(b, 3, -1, 501)) * 10
            phase = torch.rand_like(amp) * 6.283185
            phase[..., 0] = 0
            phase[..., -1] = 0
            return torch.fft.irfft(torch.polar(amp, phase), n=1000).flatten(2)
        t = torch.arange(l // 20, device=D)[:, None] / (l // 20) + torch.arange(
            5, device=D
        )[None, :] / (l // 4)
        t = t.expand(b, -1, -1)
        d = torch.stack([torch.sin(6.283185 * t), torch.cos(6.283185 * t)], -1)
        u, v = (23, 24) if self.a == "slide" else (31, 32)
        x, s = self.h(
            c, d, c[:, v, None, None].expand_as(t), c[:, u, None, None].expand_as(t), t
        )
        w = 1 - torch.exp(-s / 5)
        w = w * torch.cat(
            [torch.ones_like(w[:, :, :1]), (1 - w).cumprod(2)[:, :, :-1]], 2
        )
        return (x * w).sum(2).reshape(b, l, 3).transpose(1, 2)


def spec(x):
    return torch.fft.rfft(x.reshape(len(x), 3, -1, 1000)).abs()


def objective(k, p, y):
    if k == "mech":
        return F.l1_loss(p, y)
    return (
        (spec(p).log1p() - spec(y).log1p()).abs().mean()
        + 0.3
        * (p.square().mean(-1).add(1e-7).sqrt() - y.square().mean(-1).add(1e-7).sqrt())
        .abs()
        .mean()
        + 0.1 * F.l1_loss(p, y)
    )


def ck(f, a, k):
    return out / f"{f}_{a}_{k}.pt"


def fit(f, a, k, tr, va):
    torch.manual_seed(2028 + f)
    net = Net(k, a).to(D)
    op = torch.optim.AdamW(net.parameters(), lr=0.003)
    path = ck(f, a, k)
    best = 1e20
    hist = []
    state = None
    if path.exists():
        d = load(path)
        net.load_state_dict(d["last"])
        op.load_state_dict(d["optimizer"])
        hist = d["history"]
        state = d["best"]
        best = d["score"]
    chans = low[a] if k == "mech" else [3, 4, 5]
    c, y = tr[a]
    v, z = va[a]
    y = y[:, chans, : length[a]]
    z = z[:, chans, : length[a]]
    for e in range(len(hist), 31):
        torch.manual_seed(2028 + f * 100 + e)
        net.train()
        if e:
            # Fixed budget of 12 shuffled minibatches per update round for large splits.
            for i in torch.randperm(len(c), device=D)[:384].split(32):
                op.zero_grad()
                loss = objective(k, net(c[i]), y[i])
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1)
                op.step()
        with torch.no_grad():
            net.eval()
            torch.manual_seed(2028)
            pred = torch.cat([net(u) for u in v.split(32)])
            score = objective(k, pred, z).item()
            assert np.isfinite(score)
        hist.append(score)
        if score < best:
            best = score
            state = copy.deepcopy(net.state_dict())
        if e % 10 == 0:
            save(
                dict(
                    best=state,
                    last=net.state_dict(),
                    optimizer=op.state_dict(),
                    history=hist,
                    score=best,
                ),
                path,
            )
    print(f, a, k, round(hist[0], 5), round(best, 5), np.argmin(hist))
    assert best < hist[0], (f, a, k)


def arfit(f, a, tr):
    c, y = tr[a]
    y = y[:, 3:6, : length[a]]
    # Conditional AR via nearest-neighbour mixing of positive semidefinite training autocorrelations.
    s = y.reshape(len(c), 3, -1, 1000)
    corr = (
        torch.fft.irfft(torch.fft.rfft(s, n=2000).abs().square(), n=2000)[..., :25]
        / 1000
    )
    save((c, corr), ck(f, a, "ar"))


def ar(f, a, v):
    c, r = load(ck(f, a, "ar"))
    dist, idx = torch.cdist(v, c).topk(5, largest=False)
    w = (dist + 0.1).reciprocal()
    w /= w.sum(1, keepdim=True)
    mat = (r[idx] * w[:, :, None, None, None]).sum(1).cpu().numpy().astype(float)
    rng = np.random.default_rng(2028)
    result = []
    for x in mat.reshape(-1, 25):
        x[0] = x[0] * 1.001 + 1e-8
        a1 = solve_toeplitz(x[:-1], x[1:])
        result.append(
            lfilter(
                [np.sqrt(max(x[0] - a1 @ x[1:], 1e-10))],
                np.r_[1, -a1],
                rng.standard_normal(1200),
            )[200:]
        )
    return torch.tensor(
        np.array(result).reshape(len(v), 3, -1), device=D, dtype=torch.float32
    )


@torch.no_grad()
def evaluate(f, split, data):
    rows = []
    for a, (v, z) in data.items():

        def infer(k):
            net = Net(k, a).to(D)
            net.load_state_dict(load(ck(f, a, k))["best"])
            net.eval()
            torch.manual_seed(2028)
            return torch.cat([net(x) for x in v.split(32)])

        pred = torch.zeros_like(z)
        pred[:, low[a], : length[a]] = infer("mech")
        for k, n in zip(["field", "dft", "ar"], models):
            if a != "press":
                pred[:, 3:6, : length[a]] = ar(f, a, v) if k == "ar" else infer(k)
            scores = []
            for x, y in zip(pred.split(32), z.split(32)):
                d = action_reconstruction_loss(a, x, y)
                scores.append(
                    torch.stack([d["total_per_sample"], d["mae_per_sample"]], 1)
                )
            s = torch.cat(scores).mean(0)
            assert torch.isfinite(s).all()
            rows.append([f, n, a, len(v), *s.tolist()])
    df = pd.DataFrame(
        rows, columns=["Fold", "Method", "Action", "N", "Macro Total", "Macro MAE"]
    )
    df.to_csv(out / f"{split}{f}.csv", index=False)
    print("PASS", f, split)


def main():
    out.mkdir(exist_ok=True)
    for f in range(1, 6):
        if (out / f"val{f}.csv").exists():
            continue
        tr = get(f, "train")
        va = get(f, "val")
        for a in length:
            fit(f, a, "mech", tr, va)
            if a != "press":
                for k in ["field", "dft"]:
                    fit(f, a, k, tr, va)
                arfit(f, a, tr)
        evaluate(f, "val", va)
        del tr, va
    lock = out / "lock.json"
    dig = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in list(out.glob("*.pt")) + [Path("macro.py"), Path("field.py")]
    }
    if lock.exists():
        assert json.loads(lock.read_text()) == dig
    else:
        lock.write_text(json.dumps(dig))
    for f in range(1, 6):
        if not (out / f"test{f}.csv").exists():
            evaluate(f, "test", get(f, "test"))
    x = pd.concat([pd.read_csv(out / f"test{f}.csv") for f in range(1, 6)])
    assert len(x) == 45 and x.groupby("Method").N.sum().eq(2975).all()
    y = x.groupby(["Method", "Fold"])[["Macro Total", "Macro MAE"]].mean()
    y.to_csv(out / "fold.csv")
    s = y.groupby("Method").agg(["mean", "std"])
    s.to_csv(out / "summary.csv")
    print(s.to_string())


if __name__ == "__main__":
    main()
