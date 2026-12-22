# Periodic Fourier–Chebyshev Neural-Spectral Continuation for Large-$D$ DSS EKG Collapse

Code, checkpoints, and figure reproduction scripts for the manuscript:

> **Periodic Fourier–Chebyshev Neural-Spectral Continuation for Large-$D$ Discretely Self-Similar Einstein–Massless Klein–Gordon Collapse**  
> Mirza Mudassar Hussain, M. Z. Bhatti, and Jamshaid Ul Rahman  
> Institute of Mathematics, University of the Punjab, Lahore, Pakistan  
> Abdus Salam School of Mathematical Sciences, Government College University, Lahore, Pakistan  
> Contact: `mudasser.mh@gmail.com` | ORCID: [0009-0002-1897-5458](https://orcid.org/0009-0002-1897-5458)

---

## Overview

This repository provides a two-stage hybrid solver for the four-field discretely self-similar (DSS) Einstein–massless Klein–Gordon (EKG) system in $D$ spacetime dimensions with expansion parameter $\epsilon = 1/(D-1)$:

1. **Stage 1 (`PeriodicPINN`, PyTorch):** Maps the similarity coordinates $(\tau, x)$ through a seven-component period-1 Fourier feature embedding into a $2 \times 32$ $\tanh$ MLP. Trained via supervised regression against the analytic leading-order (LO) profile for 400 Adam epochs (`0.566 s` on CPU) and saved to `pinn_d300_stage1.pt`.
2. **Stage 2 (Fourier–Chebyshev Damped Newton–Raphson):** Refines the $\mathcal{O}(1)$-scaled, desingularized fields $(\Omega, f, \Pi, \hat{\Psi})$ with $\hat{\Psi} = \Psi/\epsilon$ on a tensor-product collocation grid ($N_\tau = 16$, $N_x = 12$; 768 real unknowns). Exact regularity at $x = 0$ and the self-similar horizon (SSH) normalization $f(\tau, 1) = 1$ are enforced directly in the residual.
3. **Post-processing:** Zero-padded real FFT interpolation ($N_{\tau,\mathrm{fine}} = 512$) extracts the null energy condition (NEC) boundary loci, SSH NEC bending, and effective opening angles.

---

## Key Results

| Metric | Value |
| :--- | :--- |
| Continuation range | $D \in \{500, 300, 200, 100, 70, 52, 40, 30, 25, 20\}$ |
| Newton iterations per dimension | 3 at every tested $D$ |
| Residual norm $\|R\|_\infty$ | $[1.232 \times 10^{-14},\; 4.935 \times 10^{-12}]$ |
| Total CPU time (10-dimension sweep) | `9.472 s` |
| Stage 1 checkpoint training ($D = 300$) | `0.566 s` (MSE = $1.169 \times 10^{-3}$) |
| Stage 1 → Stage 2 handoff ($D = 300$) | 4 Newton steps (`0.737 s`), $\|R\|_\infty: 1.394 \to 1.432 \times 10^{-14}$ |
| Handoff vs. continuation discrepancy | $3.824 \times 10^{-13}$ |

---

## Repository Contents

- `reproduce_neural_spectral_dss_ekg_v3.py` — Self-contained script that runs Stage 1 training, Stage 2 continuation, Fourier/Chebyshev refinement checks, NEC diagnostics, and regenerates all tables and figures.
- `pinn_d300_stage1.pt` — Saved PyTorch checkpoint for the Stage 1 `PeriodicPINN` warm-start at $D = 300$.
- `fig_architecture.png` — Two-stage neural-spectral continuation architecture diagram.
- `fig_spectral_verification_summary.png` — Multi-$D$ continuation summary (NEC loci, central peak deficit vs. $\epsilon^2$, SSH NEC bending scaling).
- `nec_spectral_vs_nnlo.png` — Spectral NEC boundary branches vs. analytic NNLO curves at $D = 500, 300, 100$.
- `fig_paper_spectral_diagnostics.png` — Shifted NEC loci, $\hat{\Psi}(\tau, x)$ waveforms, and Chebyshev/Fourier coefficient decay at $D = 300$.

---

## Requirements & Usage

Install the Python dependencies:

```bash
pip install numpy scipy torch matplotlib
