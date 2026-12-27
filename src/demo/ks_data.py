"""Kuramoto-Sivashinsky data generator (ETDRK4, Kassam & Trefethen 2005).
u_t = -u u_x - u_xx - u_xxxx, periodic on [0, L]. L=22 is chaotic.
Run:  python ks_data.py   -> ks_L22.npy (T, N) and ks_spacetime.png
"""
import numpy as np

def ks_simulate(L=22.0, N=64, dt=0.25, T_total=5000.0, burn_in=500.0, seed=0, save_every=1):
    rng = np.random.default_rng(seed)
    x = L * np.arange(N) / N
    u = 0.1 * rng.standard_normal(N)
    v = np.fft.fft(u)
    k = (2 * np.pi / L) * np.concatenate([np.arange(0, N // 2), [0], np.arange(-N // 2 + 1, 0)])
    Lop = k**2 - k**4                      # linear operator
    E, E2 = np.exp(dt * Lop), np.exp(dt * Lop / 2)
    M = 16
    r = np.exp(1j * np.pi * (np.arange(1, M + 1) - 0.5) / M)
    LR = dt * Lop[:, None] + r[None, :]
    Q  = dt * np.real(np.mean((np.exp(LR / 2) - 1) / LR, axis=1))
    f1 = dt * np.real(np.mean((-4 - LR + np.exp(LR) * (4 - 3 * LR + LR**2)) / LR**3, axis=1))
    f2 = dt * np.real(np.mean((2 + LR + np.exp(LR) * (-2 + LR)) / LR**3, axis=1))
    f3 = dt * np.real(np.mean((-4 - 3 * LR - LR**2 + np.exp(LR) * (4 - LR)) / LR**3, axis=1))
    g = -0.5j * k                          # nonlinear term: -(1/2) d/dx (u^2)
    nl = lambda v: g * np.fft.fft(np.real(np.fft.ifft(v))**2)
    out, t = [], 0.0
    for n in range(int((T_total + burn_in) / dt)):
        Nv = nl(v)
        a = E2 * v + Q * Nv;  Na = nl(a)
        b = E2 * v + Q * Na;  Nb = nl(b)
        c = E2 * a + Q * (2 * Nb - Nv);  Nc = nl(c)
        v = E * v + Nv * f1 + 2 * (Na + Nb) * f2 + Nc * f3
        v = np.fft.fft(np.real(np.fft.ifft(v)))   # keep u real (kills round-off drift)
        t += dt
        if t > burn_in and n % save_every == 0:
            out.append(np.real(np.fft.ifft(v)))
    return x, np.array(out)

if __name__ == "__main__":
    x, U = ks_simulate()
    np.save("ks_L22.npy", U.astype(np.float32))
    print("saved", U.shape, "std", U.std(), "finite", np.isfinite(U).all())
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(8, 3.5))
    plt.imshow(U[:400].T, aspect="auto", origin="lower", extent=[0, 400 * 0.25, 0, 22], cmap="RdBu_r")
    plt.xlabel("t"); plt.ylabel("x"); plt.title("Kuramoto-Sivashinsky, L=22 (chaotic)")
    plt.colorbar(label="u"); plt.tight_layout(); plt.savefig("ks_spacetime.png", dpi=150)
