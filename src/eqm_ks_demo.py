"""Minimal Equilibrium Matching (EqM) demo on Kuramoto-Sivashinsky.
Idea: learn a time-unconditional gradient field f(x_gamma | u_t) whose zero-set is the
distribution of the next state u_{t+1}; sample by gradient descent from noise; roll out autoregressively.
Run order: python ks_data.py  ->  python eqm_ks_demo.py
NOTE: written to run on a MacBook (mps). Verify c(gamma) and interpolation convention against the EqM paper.
"""
import numpy as np, torch, torch.nn as nn, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

dev = "mps" if torch.backends.mps.is_available() else "cpu"
U = np.load("ks_L22.npy"); N = U.shape[1]
n_tr = int(0.8 * len(U)); tr, te = U[:n_tr], U[n_tr:]
cur_tr = torch.tensor(tr[:-1], device=dev); nxt_tr = torch.tensor(tr[1:], device=dev)

class Net(nn.Module):                      # circular 1D CNN: input = [x_gamma, u_t] (2 channels)
    def __init__(s, ch=64, depth=5):
        super().__init__()
        s.inp = nn.Conv1d(2, ch, 5, padding=2, padding_mode="circular")
        s.blocks = nn.ModuleList([nn.Sequential(nn.GELU(), nn.Conv1d(ch, ch, 5, padding=2, padding_mode="circular")) for _ in range(depth)])
        s.out = nn.Conv1d(ch, 1, 5, padding=2, padding_mode="circular")
    def forward(s, x, cond):               # NO time/noise-level input: that is the point of EqM
        h = s.inp(torch.stack([x, cond], 1))
        for b in s.blocks: h = h + b(h)
        return s.out(h).squeeze(1)

def c_fn(g, a=0.8, lam=4.0):               # truncated decay: gradient -> 0 at data (gamma=1)
    return lam * torch.clamp((1 - g) / (1 - a), max=1.0)

net = Net().to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3)
for step in range(3000):
    i = torch.randint(0, len(cur_tr), (256,), device=dev)
    cond, x = cur_tr[i], nxt_tr[i]
    eps = torch.randn_like(x); g = torch.rand(len(x), 1, device=dev)
    xg = g * x + (1 - g) * eps
    loss = ((net(xg, cond) - (eps - x) * c_fn(g)) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 500 == 0: print(step, loss.item())

@torch.no_grad()
def sample(cond, steps=20, eta=0.25):      # gradient descent on the learned landscape
    x = torch.randn_like(cond)
    for _ in range(steps): x = x - eta * net(x, cond)
    return x

@torch.no_grad()
def rollout(u0, T):
    u = torch.tensor(u0, device=dev)[None]; out = [u[0].cpu().numpy()]
    for _ in range(T): u = sample(u); out.append(u[0].cpu().numpy())
    return np.array(out)

T = 200; truth = te[:T + 1]; pred = rollout(te[0], T)
err = np.linalg.norm(pred - truth, axis=1) / np.linalg.norm(truth, axis=1)
print("rel. error at t=10,25,50 steps:", err[[10, 25, 50]])
fig, ax = plt.subplots(1, 3, figsize=(13, 3.5))
for a, d, t in zip(ax[:2], [truth, pred], ["Truth (KS solver)", "EqM rollout"]):
    a.imshow(d.T, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-3, vmax=3); a.set_title(t)
ax[2].plot(err); ax[2].set_title("Relative error vs rollout step"); plt.tight_layout(); plt.savefig("eqm_demo.png", dpi=150)
