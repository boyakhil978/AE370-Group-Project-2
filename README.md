# Breathing-crack cantilever: simulation and crack identification

**AE 370 (Aerospace Numerical Methods), Fall 2026, Group Project 2:** *A numerical method for an initial boundary value problem*

A fatigue crack in a beam *breathes*: it opens when bending puts the cracked face in tension and closes when the face is in compression. This makes a linear structure vibrate nonlinearly. We model a cantilever (for example, a wing spar) with a breathing crack as an initial boundary value problem (IBVP), solve it with a method we implemented from scratch, and use the solver to

1. map how crack location $x_c$ and crack stiffness $\kappa$ change the beam's frequency and harmonic content, and
2. **identify the crack** ($x_c$, $\kappa$) from tip-displacement data by Gauss–Newton shooting, including what goes wrong if a linear (always-open) crack model is used instead.

The report source is [main.tex](main.tex) (compiled on Overleaf); its figures are in [report/figures/](report/figures/).

---

## The IBVP (non-dimensional)

$$
w_{tt} + c\,w_t + w_{xxxx} = f(x,t), \qquad x \in (0,x_c)\cup(x_c,1),
$$

- **Clamped root:** $w(0,t) = w_x(0,t) = 0$.
- **Free tip:** $w_{xx}(1,t) = w_{xxx}(1,t) = 0$.
- **Crack** (rotational spring): $w$, $w_{xx}$ and $w_{xxx}$ are continuous across $x_c$, the slope jumps by $\delta = [\![w_x]\!]$, and $w_{xx}(x_c) = s(\delta)$.
- **Bilinear breathing law:** $s = \kappa\,\delta$ when the crack is open ($\delta > 0$). When it is closed, $\delta = 0$ (rigid, like an intact section).
- **Initial condition:** a release test. The beam is held under a uniform load, which opens the crack, and the load is removed at $t = 0$.

## The method

| Piece | Choice | Why |
|---|---|---|
| Space | Hermite-cubic Galerkin FE, with a node at $x_c$ and a duplicated slope DOF there | Handles the slope jump naturally through the weak form; $\mathcal{O}(\Delta x^4)$ frequencies |
| Time | **BDF2** (started with backward Euler), written from scratch | Stiff semi-discrete system ($\omega_{\max}\sim \Delta x^{-2}$): BDF2's stability region contains the whole imaginary axis, and it damps unresolved modes ($|\zeta|\to0$ as $|w|\to\infty$), which crack switching excites. The trapezoidal rule is stable but does not damp them, and it blows up |
| Each step | Exact solve of $A q + s(g^\top q)\,g = b$ | The only nonlinearity is a monotone scalar law, so the branch is fixed by the sign of one number. No Newton iterations, and $A$ is Cholesky-factored once |
| Identification | Gauss–Newton shooting on $(x_c, \ln\kappa)$, started from a coarse grid | Every residual is a forward IBVP solve. The misfit has local minima |

No library time integrator is used. SciPy is used only for the linear algebra (`cho_factor`/`cho_solve`, `eigh`) and for root bracketing in the exact verification solutions.

## Repository layout

```
crackbeam/                 # the numerical method (no plotting)
  model.py                 #   mesh, Hermite element matrices, M/K/g assembly, load vectors
  integrator.py            #   BDF2 / trapezoidal time marching, exact bilinear step solve, statics
  analytic.py              #   exact modes in the linear limits (intact, always-open), for verification
  identify.py              #   Gauss-Newton shooting
studies/                   # scripts that use crackbeam/ to produce every figure and number
  common.py                #   shared settings (N = 20, dt = 1e-3), plot style, signal helpers
  verification.py          #   convergence in space and time, exact-solution checks, energy
  dynamics.py              #   results: frequency drop and harmonics vs (x_c, kappa)
  identification.py        #   results: misfit landscape, noise study, breathing vs linear model
  run_all.py               #   runs the three studies in order
tests/test_crackbeam.py    # fast unit checks (statics vs beam theory, exact modes, solver)
report/                    # report sections (method, results, conclusions) and generated figures
results/                   # generated numbers (JSON) and run logs; every number in the report is here
.github/workflows/         # runs the unit tests on every push
main.tex                   # report (compiled on Overleaf)
```

## Reproducing the results

From the repository root:

```bash
pip install -r requirements.txt
python -m pytest -q                    # unit checks, including the BDF2 order test
python -m studies.run_all              # every figure and number (about 25 min)
```

Or run one study at a time: `python -m studies.verification` (about 5 min), `studies.dynamics` (about 5 min), `studies.identification` (about 15 min; it caches its model grids in `results/`).

Each script writes its figures to `report/figures/` and its numbers to `results/`.

## Contributions

*To be completed by the group:* each member's roles and approximate percentage.

## AI Acknowledgement

Claude AI was used as a coding and writing assistant to explore candidate methods and to draft the solver, study scripts and report text. The group recast the method in the course framework (weak form, Galerkin, stability regions in $w=\Delta t\lambda$, local truncation error), and reviewed, tested and edited all AI output.
