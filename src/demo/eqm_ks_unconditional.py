"""
Equilibrium Matching (EqM) on the Kuramoto-Sivashinsky (KS) equation:
learn the STEADY-STATE distribution of snapshots and sample it from noise.

Pipeline (matches the proposal):
  KS solver (ETDRK4) -> snapshots -> per-Fourier-mode scaling -> mix with noise
  -> U-Net predicts the arrow (eps - x) c(gamma)  [no noise-level input]
  -> sample by gradient descent -> undo scaling -> check against the true flow.

Checks: energy spectrum, PDFs of u and u_x (kurtosis, Wasserstein distance),
nearest-neighbour distance, and the solver test (evolve generated fields with the
true KS solver and watch the mean energy).
Controls: (a) Gaussian random field with the true spectrum, (b) flow matching.
"""
import argparse, time
import numpy as np, torch, torch.nn as nn
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import kurtosis, wasserstein_distance

# ----------------------------------------------------------------------------
# 1. KS solver: u_t + u u_x + u_xx + u_xxxx = 0, periodic, ETDRK4
#    (Kassam & Trefethen 2005). Works on a batch of fields, shape [B, N].
# ----------------------------------------------------------------------------
class KS:
    def __init__(self, L=22.0, N=64, dt=0.25, M=32):
        self.L, self.N, self.dt = L, N, dt
        k = 2 * np.pi / L * np.fft.fftfreq(N, d=1.0 / N)
        k[N // 2] = 0.0                       # drop the ambiguous Nyquist derivative
        self.g = -0.5j * k                    # nonlinear term: -(1/2) d/dx (u^2)
        Lin = k**2 - k**4                     # linear part (u_xx and u_xxxx)
        h = dt
        self.E, self.E2 = np.exp(h * Lin), np.exp(h * Lin / 2)
        r = np.exp(1j * np.pi * (np.arange(1, M + 1) - 0.5) / M)   # contour integral
        LR = h * Lin[:, None] + r[None, :]
        re = lambda z: np.real(np.mean(z, axis=1))
        self.Q  = h * re((np.exp(LR / 2) - 1) / LR)
        self.f1 = h * re((-4 - LR + np.exp(LR) * (4 - 3 * LR + LR**2)) / LR**3)
        self.f2 = h * re((2 + LR + np.exp(LR) * (-2 + LR)) / LR**3)
        self.f3 = h * re((-4 - 3 * LR - LR**2 + np.exp(LR) * (4 - LR)) / LR**3)

    def nl(self, v):
        return self.g * np.fft.fft(np.real(np.fft.ifft(v, axis=-1)) ** 2, axis=-1)

    def step(self, v):                        # one ETDRK4 step in Fourier space
        Nv = self.nl(v)
        a = self.E2 * v + self.Q * Nv;            Na = self.nl(a)
        b = self.E2 * v + self.Q * Na;            Nb = self.nl(b)
        c = self.E2 * a + self.Q * (2 * Nb - Nv); Nc = self.nl(c)
        v = self.E * v + Nv * self.f1 + 2 * (Na + Nb) * self.f2 + Nc * self.f3
        # keep the field exactly real (roundoff in the non-conjugate part would otherwise grow
        # at the linear growth rate and blow up long runs) and remove the undamped Nyquist mode
        v = np.fft.fft(np.real(np.fft.ifft(v, axis=-1)), axis=-1)
        v[..., self.N // 2] = 0.0
        return v

    def evolve(self, u0, n_steps, save_every=1):
        v = np.fft.fft(u0, axis=-1); out = [np.real(np.fft.ifft(v, axis=-1))]
        for i in range(1, n_steps + 1):
            v = self.step(v)
            if i % save_every == 0: out.append(np.real(np.fft.ifft(v, axis=-1)))
        return np.stack(out)                  # [T, B, N]


def make_dataset(ks, n_snap, transient=2000, stride=None, seed=0):
    rng = np.random.default_rng(seed)
    u0 = 0.1 * rng.standard_normal((1, ks.N)); u0 -= u0.mean()
    v = np.fft.fft(u0, axis=-1)
    for _ in range(transient): v = ks.step(v)           # discard the initial transient
    u = np.real(np.fft.ifft(v, axis=-1))
    if stride is None:                                  # choose spacing from the autocorrelation
        pilot = ks.evolve(u, 800)[:, 0]                 # 800 steps = 200 time units
        pilot = pilot - pilot.mean()
        ac = np.array([np.mean(pilot[:len(pilot) - l] * pilot[l:]) for l in range(len(pilot) // 2)])
        ac /= ac[0]
        below = np.where(np.abs(ac) < 0.05)[0]
        stride = int(below[0]) if len(below) else 40
        stride = max(stride, 8)
        print(f"autocorrelation first below 0.05 at lag {stride} steps = {stride*ks.dt:.1f} time units")
    traj = ks.evolve(u, n_snap * stride, save_every=stride)[1:, 0]     # [n_snap, N]
    return traj.astype(np.float64), stride


# ----------------------------------------------------------------------------
# 2. Per-Fourier-mode scaling (design choice of this project, not part of EqM)
# ----------------------------------------------------------------------------
class ModeScaler:
    """Divide each Fourier mode by its standard deviation (fit on training data only).
    Modes whose standard deviation is below floor_rel * (largest one) are not modelled at all:
    they are set to zero, instead of being amplified from numerical noise. k = 0 is dropped too
    (the KS field has zero mean)."""
    def __init__(self, train, floor_rel=1e-4):
        c = np.fft.rfft(train, axis=-1, norm="ortho")
        sig = np.sqrt(np.mean(np.abs(c) ** 2, axis=0))
        self.N = train.shape[-1]
        self.keep = sig >= floor_rel * sig[1:].max()
        self.keep[0] = False
        self.sig = np.where(self.keep, sig, 1.0)
        # real N x N matrix that removes the unmodelled modes (used to filter the noise)
        P = np.fft.irfft(self.keep * np.fft.rfft(np.eye(self.N), axis=-1, norm="ortho"),
                         n=self.N, axis=-1, norm="ortho")
        self.P = P
    def fwd(self, u):
        c = np.fft.rfft(u, axis=-1, norm="ortho") * self.keep
        return np.fft.irfft(c / self.sig, n=self.N, axis=-1, norm="ortho")
    def inv(self, x):
        c = np.fft.rfft(x, axis=-1, norm="ortho") * self.keep
        return np.fft.irfft(c * self.sig, n=self.N, axis=-1, norm="ortho")


# ----------------------------------------------------------------------------
# 3. Network: small 1D U-Net, circular padding. NO noise-level input for EqM.
#    (in_ch = 2 only for the flow-matching control, where the time t is a channel)
# ----------------------------------------------------------------------------
def conv(i, o, k=3, s=1):
    return nn.Conv1d(i, o, k, stride=s, padding=k // 2, padding_mode="circular")

class Block(nn.Module):
    def __init__(s, ch):
        super().__init__()
        s.n1, s.c1 = nn.GroupNorm(8, ch), conv(ch, ch)
        s.n2, s.c2 = nn.GroupNorm(8, ch), conv(ch, ch)
        s.act = nn.GELU()
    def forward(s, x):
        h = s.c1(s.act(s.n1(x))); h = s.c2(s.act(s.n2(h))); return x + h

class UNet1D(nn.Module):
    def __init__(s, in_ch=1, base=32):
        super().__init__()
        c1, c2, c3 = base, 2 * base, 4 * base
        s.inp = conv(in_ch, c1)
        s.e1 = Block(c1); s.d1 = conv(c1, c2, 3, 2)          # 64 -> 32
        s.e2 = Block(c2); s.d2 = conv(c2, c3, 3, 2)          # 32 -> 16
        s.mid = nn.Sequential(Block(c3), Block(c3))
        s.u2 = conv(c3, c2); s.m2 = Block(2 * c2); s.r2 = conv(2 * c2, c2)
        s.u1 = conv(c2, c1); s.m1 = Block(2 * c1); s.r1 = conv(2 * c1, c1)
        s.out = conv(c1, in_ch if False else 1)
        s.up = nn.Upsample(scale_factor=2, mode="nearest")
    def forward(s, x):                                       # x: [B, in_ch, N]
        h0 = s.e1(s.inp(x)); h1 = s.e2(s.d1(h0)); h = s.mid(s.d2(h1))
        h = s.r2(s.m2(torch.cat([s.u2(s.up(h)), h1], 1)))
        h = s.r1(s.m1(torch.cat([s.u1(s.up(h)), h0], 1)))
        return s.out(h)


# ----------------------------------------------------------------------------
# 4. EqM training and sampling (paper: truncated decay, a = 0.8, multiplier 4)
# ----------------------------------------------------------------------------
def c_fn(g, a=0.8, lam=4.0):                    # c = lam for g <= a, then linear down to 0 at g = 1
    return lam * torch.clamp((1 - g) / (1 - a), max=1.0)

def train_eqm(X, P, steps, bs, lr, dev, seed=0):
    torch.manual_seed(seed)
    net = UNet1D(1).to(dev); opt = torch.optim.AdamW(net.parameters(), lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for it in range(steps):
        x = X[torch.randint(0, len(X), (bs,), device=dev)][:, None]          # [B,1,N]
        eps = torch.randn_like(x) @ P; g = torch.rand(bs, 1, 1, device=dev)
        xg = g * x + (1 - g) * eps                                             # x_gamma
        loss = ((net(xg) - (eps - x) * c_fn(g)) ** 2).mean()                  # gamma is NOT given to net
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if it % max(1, steps // 5) == 0: print(f"  EqM step {it:5d} loss {loss.item():.4f}")
    return net

@torch.no_grad()
def sample_eqm(net, P, n, N, steps, eta, dev, seed=1):
    torch.manual_seed(seed)
    x = torch.randn(n, 1, N, device=dev) @ P
    for _ in range(steps): x = x - eta * net(x)                               # gradient descent
    return x[:, 0]

def train_fm(X, P, steps, bs, lr, dev, seed=0):       # control: flow matching, time t as an input channel
    torch.manual_seed(seed)
    net = UNet1D(2).to(dev); opt = torch.optim.AdamW(net.parameters(), lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for it in range(steps):
        x = X[torch.randint(0, len(X), (bs,), device=dev)][:, None]
        eps = torch.randn_like(x) @ P; t = torch.rand(bs, 1, 1, device=dev)
        xt = t * x + (1 - t) * eps
        inp = torch.cat([xt, t.expand_as(xt)], 1)
        loss = ((net(inp) - (x - eps)) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if it % max(1, steps // 5) == 0: print(f"  FM  step {it:5d} loss {loss.item():.4f}")
    return net

@torch.no_grad()
def sample_fm(net, P, n, N, steps, dev, seed=1):
    torch.manual_seed(seed)
    x = torch.randn(n, 1, N, device=dev) @ P
    for i in range(steps):
        t = torch.full_like(x, i / steps)
        x = x + (1.0 / steps) * net(torch.cat([x, t], 1))
    return x[:, 0]


# ----------------------------------------------------------------------------
# 5. Evaluation
# ----------------------------------------------------------------------------
def spectrum(u):                                  # E(k) = mean |u_k|^2, k = 1 .. N/2
    return np.mean(np.abs(np.fft.rfft(u, axis=-1, norm="ortho")) ** 2, axis=0)[1:]

def d_dx(u, L):
    k = 2 * np.pi / L * np.fft.rfftfreq(u.shape[-1], d=1.0 / u.shape[-1])
    return np.fft.irfft(1j * k * np.fft.rfft(u, axis=-1), n=u.shape[-1], axis=-1)

def metrics(name, gen, ref, train, L, keep):
    s_g, s_r = spectrum(gen), spectrum(ref)
    spec_err = np.mean(np.abs(np.log10(s_g[keep[1:]] / s_r[keep[1:]])))   # mean |log10 ratio| over modelled k
    ux_g, ux_r = d_dx(gen, L), d_dx(ref, L)
    rng = np.random.default_rng(0)
    sub = lambda a, n=20000: rng.choice(a.ravel(), min(n, a.size), replace=False)
    w_u, w_ux = wasserstein_distance(sub(gen), sub(ref)), wasserstein_distance(sub(ux_g), sub(ux_r))
    kg, kr = kurtosis(gen.ravel()), kurtosis(ref.ravel())
    kxg, kxr = kurtosis(ux_g.ravel()), kurtosis(ux_r.ravel())
    nn_g = np.min(np.linalg.norm(gen[:300, None] - train[None], axis=-1), axis=1).mean()
    nn_r = np.min(np.linalg.norm(ref[:300, None] - train[None], axis=-1), axis=1).mean()
    print(f"{name:<18} spec err {spec_err:6.3f} | W1(u) {w_u:6.3f} W1(u_x) {w_ux:6.3f} | "
          f"kurt u {kg:5.2f} (ref {kr:5.2f}) u_x {kxg:5.2f} (ref {kxr:5.2f}) | NN dist {nn_g:6.2f} (test {nn_r:6.2f})")
    return spec_err

def solver_test(ks, fields, T=100.0):             # evolve with the TRUE solver, track mean energy
    n = int(T / ks.dt)
    traj = ks.evolve(fields, n)                    # [T, B, N]
    return 0.5 * np.mean(traj**2, axis=(1, 2))


# ----------------------------------------------------------------------------
# 6. Main
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_snap", type=int, default=6000)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)       # the paper uses 1e-4 (ImageNet); sweep it
    ap.add_argument("--gd_steps", type=int, default=250)
    ap.add_argument("--n_gen", type=int, default=1000)
    ap.add_argument("--skip_fm", action="store_true")
    ap.add_argument("--n_sweep", type=int, default=300)      # samples used to pick the step size eta
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else
                       "mps" if torch.backends.mps.is_available() else "cpu")
    print("device:", dev)
    t0 = time.time()
    ks = KS()
    data, stride = make_dataset(ks, args.n_snap)
    print(f"data: {data.shape}, spacing {stride*ks.dt:.1f} time units, {time.time()-t0:.0f}s")

    # separate blocks of time, with a gap between them
    n = len(data); gap = 5
    i_tr, i_va = int(0.8 * n), int(0.9 * n)
    train, val, test = data[:i_tr - gap], data[i_tr:i_va - gap], data[i_va:]
    print("energy in the three blocks:", [round(float(0.5 * np.mean(a**2)), 3) for a in (train, val, test)])

    scaler = ModeScaler(train)
    X = torch.tensor(scaler.fwd(train), dtype=torch.float32, device=dev)
    P = torch.tensor(scaler.P, dtype=torch.float32, device=dev)
    print("scaled train std:", float(X.std()), "| modelled Fourier modes (k >= 1):", int(scaler.keep.sum()), "of", ks.N // 2)

    print("training EqM"); net = train_eqm(X, P, args.steps, args.bs, args.lr, dev)

    # sweep the sampling step size on the validation block (this is the 'sweep eta' step)
    best = None
    for eta in [0.001, 0.002, 0.004, 0.008]:
        g = scaler.inv(sample_eqm(net, P, args.n_sweep, ks.N, args.gd_steps, eta, dev).cpu().numpy().astype(np.float64))
        e = np.mean(np.abs(np.log10(spectrum(g)[scaler.keep[1:]] / spectrum(val)[scaler.keep[1:]])))
        print(f"  eta {eta}: validation spectrum error {e:.3f}")
        if np.isfinite(e) and (best is None or e < best[0]): best = (e, eta)
    eta = best[1]; print("chosen eta:", eta)

    gen = scaler.inv(sample_eqm(net, P, args.n_gen, ks.N, args.gd_steps, eta, dev).cpu().numpy().astype(np.float64))
    gauss = scaler.inv(np.random.default_rng(5).standard_normal((args.n_gen, ks.N)))   # control (a)
    results = {"EqM": gen, "Gaussian control": gauss}
    if not args.skip_fm:
        print("training flow-matching control"); fm = train_fm(X, P, args.steps, args.bs, args.lr, dev)
        results["Flow matching"] = scaler.inv(sample_fm(fm, P, args.n_gen, ks.N, 100, dev).cpu().numpy().astype(np.float64))

    print("\n=== results vs held-out test block ===")
    for name, g in results.items(): metrics(name, g, test, train, ks.L, scaler.keep)
    metrics("(test block itself)", test[: len(test) // 2], test[len(test) // 2:], train, ks.L, scaler.keep)

    print("\nsolver test: mean energy over 100 time units, starting from each set of fields")
    ens = {k: solver_test(ks, v[:200]) for k, v in results.items()}
    ens["True snapshots"] = solver_test(ks, test[:200])
    for k, e in ens.items(): print(f"  {k:<18} t=0: {e[0]:.3f}  t=25: {e[100]:.3f}  t=100: {e[-1]:.3f}")

    # plots
    fig, ax = plt.subplots(1, 4, figsize=(18, 4))
    kk = np.arange(1, ks.N // 2 + 1)
    ax[0].loglog(kk, spectrum(test), "k", lw=2, label="true (test)")
    for name, g in results.items(): ax[0].loglog(kk, spectrum(g), label=name)
    ax[0].set(title="energy spectrum", xlabel="wavenumber index k", ylabel="E(k)"); ax[0].legend()
    for a, f, ttl in [(ax[1], lambda z: z, "PDF of u"), (ax[2], lambda z: d_dx(z, ks.L), "PDF of u_x")]:
        bins = np.linspace(-1, 1, 80) * np.abs(f(test)).max() * 1.2
        a.hist(f(test).ravel(), bins, density=True, histtype="step", color="k", lw=2, label="true (test)")
        for name, g in results.items(): a.hist(f(g).ravel(), bins, density=True, histtype="step", label=name)
        a.set_yscale("log"); a.set(title=ttl); a.legend()
    tt = np.arange(len(ens["True snapshots"])) * ks.dt
    for k, e in ens.items(): ax[3].plot(tt, e, label=k)
    ax[3].set(title="solver test: mean energy vs time", xlabel="time", ylabel="mean energy"); ax[3].legend()
    plt.tight_layout(); plt.savefig("eqm_ks_results.png", dpi=130)
    print("saved eqm_ks_results.png; total time", round(time.time() - t0), "s")
