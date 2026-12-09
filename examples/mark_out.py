import numpy as np
from tinygrad import Tensor
from tinygrad.helpers import Context
from tinygrad.nn.optim import Muon

CASES = [
    ("g3", [(3, 4), (3,)]),
    ("g2", [(2, 5), (2,), (2, 2, 2)]),
]
BATCHES = [
    np.array([[0.2, -0.4, 0.6, -0.1]], np.float32),
    np.array([[-0.3, 0.1, 0.5, 0.2]], np.float32),
]
NS = (3.4445, -4.775, 2.0315)


def run(shapes, fused, drop):
    Tensor.manual_seed(2)
    params = [Tensor.randn(*sh) for sh in shapes]
    opt = Muon(params, lr=0.02, momentum=0.9, weight_decay=0.01, ns_steps=5, fused=fused)
    with Context(TRAINING=1):
        for i, batch in enumerate(BATCHES):
            x = Tensor(batch)
            loss = sum((p * p).mean() for p in params) * (1 + x.reshape(-1)[0])
            loss.backward()
            if drop and i == 1:
                params[-1].grad = None
            opt.step()
            opt.zero_grad()
    return params, opt


def show(tag, shapes, fused, drop):
    print(f"== {tag} fused={int(fused)} drop={int(drop)}")
    try:
        params, opt = run(shapes, fused, drop)
    except Exception as e:
        line = str(e).splitlines()[0] if str(e).splitlines() else ""
        print(type(e).__name__, line[:160])
        return
    for i, p in enumerate(params):
        flat = p.numpy().reshape(-1)
        print(f"p{i}", " ".join(f"{x:.6f}" for x in flat[:4]), "n", int(flat.size))
    if not opt.b:
        print("nbuf 0")
        return
    print("nbuf", len(opt.b), "len", " ".join(str(int(t.numel())) for t in opt.b))
    if len(opt.b) != 1:
        return
    arr = opt.b[0].numpy().reshape(-1)
    # slice the flat buffer back into the original shapes, as (shape[0], -1) matrices like the optimizer does
    mats, pos = [], 0
    for sh in shapes:
        n = int(np.prod(sh))
        mats.append(Tensor(arr[pos:pos + n].reshape(sh)).reshape(sh[0], -1))
        pos += n
    # one orthogonalization pass over the whole strip: zero-pad the slices to a common shape, stack, newton-schulz, unpad
    rows, cols = max(m.shape[0] for m in mats), max(m.shape[1] for m in mats)
    packed = Tensor.stack(*[m.pad(((0, rows - m.shape[0]), (0, cols - m.shape[1]))) for m in mats]).newton_schulz(5, NS)
    got = np.concatenate([packed[i, :m.shape[0], :m.shape[1]].numpy().reshape(-1) for i, m in enumerate(mats)])
    # reference: orthogonalize each slice on its own, then join them back in order
    exp = np.concatenate([m.newton_schulz(5, NS).numpy().reshape(-1) for m in mats])
    print("pack", f"{float(np.max(np.abs(got - exp))):.6e}")


if __name__ == "__main__":
    for name, shapes in CASES:
        for drop in (0, 1):
            show(name, shapes, False, drop)
            show(name, shapes, True, drop)
