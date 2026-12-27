"""
Making a dataset from the Kuramoto-Sivashinsky (KS) equation:
    u_t = -u u_x - u_xx - u_xxxx   

Solver: ETDRK4, following Kassam & Trefethen.
"""

import numpy as np                       
import matplotlib.pyplot as plt          
from scipy.fft import rfft, irfft         

# Spatial Grid, initial condition, simulation parameters

L = 22.0                      # length of the periodic domain (L)
N = 64                        # number of points in grid (N)
H = 0.25                      # time step size (h)

NUM_TRAJECTORIES = 256                    # separate simulations, run side by side
TRANSIENT_TIME = 500.0                    # transient stage we discard (warm-up)
SAVE_INTERVAL = 20.0                      # time between two saved snapshots
SNAPSHOTS_PER_TRAJECTORY = 200            # snapshots saved from each simulation
RANDOM_SEED = 0                           

# Solver

class t_stepper:
    """ 
        a class that moves the solution forward by one time step.
    """

    def __init__(self,t_step,M=32):

        # wave numbers 0, 1, ..., N/2, scaled to the domain length
        k = 2 * np.pi / L * np.arange(N // 2 + 1)

        # Linear operator in Fourier space
        linear_op = k**2 - k**4

        # u*u_x = (u^2 / 2)_x, so we multiply the FFT of u^2 by -0.5jk where j^2=-1
        # pd_x= partial derivative wrt x
        self.pd_x = -0.5j * k
        self.pd_x[-1] = 0                    # zero u_x for the highest (Nyquist) frequency 

        self.full_decay = np.exp(t_step * linear_op)        # exact linear_op part, full t_step
        self.half_decay = np.exp(t_step * linear_op / 2)    # exact linear_op part, half t_step

        # The ETDRK4 weights lose accuracy when computed directly for small values,
        # So, we average them over points on a contour in the complex plane instead.
        
        arg = np.pi * (np.arange(1, M + 1) - 0.5) / M  # their angles
        circle = np.exp(1j * arg)                              # points on the circle
        z = t_step * linear_op[:, None] + circle[None, :]      # one circle per wave number

        # weight used in the three intermediate stages
        self.ED1_wt = t_step * np.mean((np.exp(z / 2) - 1) / z, axis=1).real

        # weight of the starting slope in the final update
        self.w_1 = t_step * np.mean(
        (-4 - z + np.exp(z) * (4 - 3 * z + z**2)) / z**3, axis=1).real

        # weight of the two middle slopes in the final update
        self.w_2 = t_step * np.mean(
        (2 + z + np.exp(z) * (-2 + z)) / z**3, axis=1).real

        # weight of the end slope in the final update
        self.w_3 = t_step * np.mean(
        (-4 - 3 * z - z**2 + np.exp(z) * (4 - z)) / z**3, axis=1).real
    
    def nonlinear_op(self,u_hat):
        """
            Returns the nonlinear_op term -u*u_x in Fourier space
        """
        u = irfft(u_hat, n=N, axis=-1)       # go to real space by real IFT
        return self.pd_x * rfft(u**2, axis=-1)    # square in real space, differentiate in Fourier space

    def u_step(self,u_hat):
        """
            Advances trajectories by one time step 
        """
        init_slope = self.nonlinear_op(u_hat)                     # initial slope 
        stage_a = self.half_decay * u_hat + self.ED1_wt * init_slope   # first half-h guess
        slope_a = self.nonlinear_op(stage_a)                      # slope at that guess
        stage_b = self.half_decay * u_hat + self.ED1_wt * slope_a      # better half-h guess
        slope_b =self.nonlinear_op(stage_b)                      # slope at the better guess
        stage_c = (self.half_decay * stage_a                      # full-h guess
                   + self.ED1_wt * (2 * slope_b - init_slope))    # from the earlier stages
        slope_end = self.nonlinear_op(stage_c)                    # slope at the end

        # combine the exact linear operator with the weighted slopes
        return (self.full_decay * u_hat
                + self.w_1 * init_slope
                + 2 *self.w_2 * (slope_a + slope_b)
                + self.w_3 * slope_end)
    

def advance(u_step, u_hat, duration,t_step):
    """
        to get u_T
    """
    n = duration/t_step
    for _ in range(round(n)):                      # number of time steps needed
        u_hat = u_step(u_hat)                      # take one time step
    return u_hat                                   # state at the end

def random_init_states(count, rng):
    """
    Creates random smooth initial profiles with mean 0
    count represents the number of trajectories
    rng is a random number generator which we have seeded
    """
    u_hat = np.zeros((count, N // 2 + 1), dtype=complex)        # all modes empty
    real_part = rng.standard_normal((count, 4))                 # random real parts
    imaginary_part = rng.standard_normal((count, 4))            # random imaginary parts
    u_hat[:, 1:5] = real_part + 1j * imaginary_part             # fill 4 lowest modes 
    u = irfft(u_hat, n=N, axis=-1)                              # go to real space
    u = 0.5 * u / u.std(axis=1, keepdims=True)                  # set a small amplitude
    return rfft(u, axis=-1)                                     # return in Fourier space

# Dataset 

def generate_data():
    """
        Runs the simulations and collects snapshots.
    """
    u_step = t_stepper(H).u_step                      # gives u_H ,i.e, u_hata after one time step
    rng = np.random.default_rng(RANDOM_SEED)              # random number generator
    u_hat = random_init_states(NUM_TRAJECTORIES, rng)  # starting value of u_hat
    u_hat = advance(u_step, u_hat, TRANSIENT_TIME, H)   # warm-up, not saved

    # empty table: (trajectory, snapshot, grid point)
    data = np.empty((NUM_TRAJECTORIES, SNAPSHOTS_PER_TRAJECTORY, N),
                    dtype=np.float32)

    for i in range(SNAPSHOTS_PER_TRAJECTORY):                    # for every snapshot
        u_hat = advance(u_step, u_hat, SAVE_INTERVAL, H)   # computing u_hat after the transient
        data[:, i] = irfft(u_hat, n=N, axis=-1)        # save u in real space

    # stop if any value is NaN or inf
    assert np.isfinite(data).all(), "solver blew up"
      
    return data                                        # all snapshots


# Checks

def check_t_step():
    """
        Compares u_step with step size= h with u_step with steo size = h/2. 
        A small difference means h is small enough.
    """
    start = random_init_states(4, np.random.default_rng(1)) # 4 test states
    results = []                                            # one entry per step size
    for t_step in (H, H / 2):                               # h, then h/2
        u_step = t_stepper(t_step).u_step                   # solver for the two time steps
        end = advance(u_step, start, 50, t_step)            # run up to t = 50
        results.append(irfft(end, n=N, axis=-1))            # keep the final u
    print("max difference, h vs h/2:", np.abs(results[0] - results[1]).max())


def check_data(data):
    """
        Computes steady state statistics and returns the average energy spectrum.
    """
    u = data.reshape(-1, N).astype(np.float64)    # one snapshot per row
    amplitudes = np.abs(rfft(u, axis=-1) / N)     # size of each Fourier mode
    avg_energy = np.mean(amplitudes**2, axis=0)   # average energy per mode
    centred = u - u.mean()                        # centres the u vector
    kurtosis = np.mean(centred**4) / u.var()**2   # it is a measure of how heavy the tails are

    print("number of snapshots:", len(u))
    print("largest spatial mean (should be near 0):", np.abs(u.mean(axis=1)).max())
    print("standard deviation:", u.std())
    print("kurtosis:", kurtosis)
    print("tail / peak of spectrum (should be small):", avg_energy[-5:].max() / avg_energy.max())
    return avg_energy


def save_data(data):
    """
        Splits the data by trajectory (train-80/val-10/test-10) and saves to one file.
    """
    train_end = int(0.8 * NUM_TRAJECTORIES)                  
    val_end = train_end + int(0.1 * NUM_TRAJECTORIES)        
    train = data[:train_end].reshape(-1, N)        # training data - 80%
    val = data[train_end:val_end].reshape(-1, N)   # validation data - 10%
    test = data[val_end:].reshape(-1, N)           # testing data - 10%

    np.savez_compressed(
        "ks_L22_N64.npz",                                    # file name of the datasets 
        train=train, val=val, test=test,                     # the three sets
        mean=train.mean(), std=train.std(),                  # for normalising later
        L=L, N=N, h=H, save_interval=SAVE_INTERVAL, seed=RANDOM_SEED,
    )


def plot_data(data, avg_energy):
    """
        Plots a few snapshots and the energy spectrum.
    """
    x = np.linspace(0, L, N, endpoint=False)     # grid positions
    k = 2 * np.pi / L * np.arange(1, N // 2)     # wave numbers

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))   # two panels
    left.plot(x, data[0, :3].T)                                # three snapshots
    left.set(title="Sample snapshots", xlabel="x", ylabel="u")
    right.semilogy(k, avg_energy[1:N // 2])            # log scale spectrum
    right.set(title="Mean energy spectrum", xlabel="k", ylabel="E(k)")
    plt.tight_layout()                                         # avoid overlaps
    plt.savefig("ks_check.png", dpi=150)                       # save the figure


if __name__ == "__main__":                # runs only when the file is executed
    check_t_step()                        # is the time t_step small enough?
    data = generate_data()                # simulate
    spectrum = check_data(data)           # sanity checks
    save_data(data)                       # write the dataset
    plot_data(data, spectrum)             # write the plot
