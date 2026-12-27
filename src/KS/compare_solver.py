"""
Comparing our solver (ks_dataset) with kursiv.m from Kassam & Trefethen (2005),
using the paper's parameters. Run from the same folder as ks_dataset.py.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, ifft, rfft, irfft
import ks_dataset as ks

# parameters from the paper
L = 32 * np.pi
N = 128
H = 0.25
M = 16
TMAX = 150

x = L * np.arange(1, N + 1) / N
u0 = np.cos(x / 16) * (1 + np.sin(x / 16))


def paper_version():
    """Direct Python port of kursiv.m (full complex FFT)"""
    k = np.r_[0:N//2, 0, -N//2+1:0] / 16
    linearop = k**2 - k**4
    full_decay = np.exp(H *linearop)
    half_decay = np.exp(H *linearop / 2)
    r = np.exp(1j * np.pi * (np.arange(1, M + 1) - 0.5) / M)
    LR = H *linearop[:, None] + r[None, :]
    Q = H * np.mean((np.exp(LR/2) - 1) / LR, axis=1).real
    f1 = H * np.mean((-4 - LR + np.exp(LR)*(4 - 3*LR + LR**2)) / LR**3, axis=1).real
    f2 = H * np.mean((2 + LR + np.exp(LR)*(-2 + LR)) / LR**3, axis=1).real
    f3 = H * np.mean((-4 - 3*LR - LR**2 + np.exp(LR)*(4 - LR)) / LR**3, axis=1).real
    g = -0.5j * k
    nonlinearop = lambda v: g * fft(ifft(v).real**2)

    v = fft(u0)
    out = [u0]
    for n in range(1, round(TMAX / H) + 1):
        Nv = nonlinearop(v)
        a = half_decay*v + Q*Nv
        Na = nonlinearop(a)
        b = half_decay*v + Q*Na
        Nb = nonlinearop(b)
        c = half_decay*a + Q*(2*Nb - Nv)
        Nc = nonlinearop(c)
        v = full_decay*v + Nv*f1 + 2*(Na + Nb)*f2 + Nc*f3
        if n % 4 == 0:                       # save every 1 time unit
            out.append(ifft(v).real)
    return np.array(out)


def our_version():
    """Our class, with the paper's L, N and M."""
    ks.L, ks.N = L, N
    step = ks.t_stepper(H, M=M).u_step
    u_hat, out = rfft(u0), [u0]
    for n in range(1, round(TMAX / H) + 1):
        u_hat = step(u_hat)
        if n % 4 == 0:
            out.append(irfft(u_hat, n=N))
    return np.array(out)


paper, ours = paper_version(), our_version()
diff = np.abs(paper - ours).max(axis=1)
for t in (10, 50, 100, 150):
    print(f"t = {t:3d}   max |paper - ours| = {diff[t]:.2e}")

fig, axis = plt.subplots(1, 3, figsize=(13, 4))
for a, data, title in zip(axis, (paper, ours), ("kursiv.m port", "our t_stepper")):
    a.imshow(data, origin="lower", aspect="auto", extent=[0, L, 0, TMAX])
    a.set(title=title, xlabel="x", ylabel="t")
axis[2].semilogy(np.arange(1, TMAX + 1), diff[1:])
axis[2].set(title="max difference", xlabel="t")
plt.tight_layout()
plt.savefig("kt2005_compare.png", dpi=150)
