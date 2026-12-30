# Optical solitons in fibers

How can a pulse of light travel through a fiber without spreading out? This Python simulation revisits my TIPE project by sending the same pulse through **3.86 km of lossless fiber** with and without the Kerr effect.

Dispersion alone increases the pulse’s [RMS width](results/widths.csv) from **11.61 to 20.93 ps**. At a peak power of 61.04 mW, the Kerr effect balances dispersion. The pulse forms a fundamental soliton and keeps its shape, with a simulated width of **11.60 ps** at the output.

![Power profiles after 3.86 km and pulse width along the fiber. The soliton stays narrow while dispersion alone broadens the pulse.](results/comparison.png)

## Run locally

```bash
git clone https://github.com/BenoitVitiello/soliton-wave-propagation.git
cd soliton-wave-propagation
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
```

Open `outputs/comparison.png` to see the plot. Edit [the pulse and fiber parameters](configs/tipe.json) to try another setup.

- `python main.py --full` also simulates a Gaussian pulse, isolates each physical effect and checks convergence.
- `python -m unittest` runs the tests.

The [solver](soliton_tipe/core.py) uses the split-step Fourier method to solve the nonlinear Schrödinger equation. With 1,024 steps, the relative L² error in the soliton’s complex field is **0.071%** against the exact solution.
