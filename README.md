# Part 1 : Equilibrium Matching on the Kuramoto-Sivashinsky Equation

## Run locally

You need Python 3 and Git.

```bash
git clone https://github.com/chetan-iitr/BYOP_26-27.git
cd BYOP_26-27

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Run all commands from the top folder of the repository.

### Demo

```bash
# simulate the KS equation
python src/demo/ks_data.py

# quick check of the EqM pipeline (the numbers are not meaningful)
python src/demo/eqm_ks_unconditional.py --n_snap 500 --steps 200 --n_gen 200 --n_sweep 100 --skip_fm

# full run (slow on CPU)
python src/demo/eqm_ks_unconditional.py
```
### Actual build after literature and repo reviews
#### KS dataset 

```bash
python src/KS/ks_dataset.py
```

This prints sanity checks and saves `ks_L22_N64.npz` (train, validation and test sets) and `ks_check.png`.

#### Solver comparison

```bash
python src/KS/compare_solver.py
```

Compares our solver with a Python port of kursiv.m (Kassam & Trefethen, 2005), using the paper's parameters (L = 32π, N = 128, M = 16, H = 0.25, t up to 150). It prints the largest difference at t = 10, 50, 100 and 150 and saves compare_solver.png.

## Run in Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chetan-iitr/BYOP_26-27/blob/main/notebooks/run.ipynb)

1. Click the badge to open `run.ipynb`.
2. Run the setup cell of the section you want, then the cells below it in order.
3. For the full demo run, first choose **Runtime > Change runtime type > T4 GPU**.
