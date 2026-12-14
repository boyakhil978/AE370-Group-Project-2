# BreathingCrackStiffnessIndentification

**AE 370 (Aerospace Numerical Methods), Fall 2026, Group Project 2:** *A numerical method for an initial boundary value problem*

We model a cantilever beam with a **breathing crack** as a nonlinear initial boundary value problem (IBVP). We solve it with a numerical method we write ourselves, and then work backwards: we **identify the crack stiffness parameters** by shooting against tip-displacement data.

> Status: work in progress. Sections marked *TBD* will be filled in as the group settles the final premise, method, and results.

---

## 1. Premise

Fatigue cracks in aerospace structures (wing spars, rotor and turbine blades, control-surface brackets) often *breathe*. The crack opens when the local bending moment puts the cracked face in tension and closes when it is in compression. A breathing crack makes the beam's stiffness depend on its own deformation, so the vibration response is **nonlinear**: you see super-harmonics, bilinear "effective" frequencies, and a response that depends on amplitude. That nonlinearity is a damage signature that a linear modal model does not capture.

**Questions we want to answer:**

1. How do the crack location $x_c$ and the open-crack stiffness $k_c$ shape the cantilever's free and forced tip response?
2. Given a measured (or synthetic) tip-displacement history, can we **recover $k_c$, and possibly $x_c$,** by shooting? How well-posed is that inverse problem, and how sensitive is it to noise?
3. *(TBD)* For what crack depths and excitation amplitudes does the breathing nonlinearity become detectable compared with an always-open crack?

### Why this needs an IBVP, and why it needs numerics

The beam deflection $w(x,t)$ depends on both space and time. Its evolution follows a PDE with boundary conditions at the root and tip, interface conditions at the crack, and initial conditions. Because the crack switches between open and closed depending on the sign of the local curvature, the problem is **piecewise-linear and non-smooth**. Modal superposition no longer decouples it, and no closed-form solution exists for general parameters. Numerical time marching is therefore required.

### The IBVP (Euler–Bernoulli cantilever with a breathing crack)

On each segment $x \in (0, x_c)$ and $x \in (x_c, L)$:

$$
\rho A\, \frac{\partial^2 w}{\partial t^2} + c\, \frac{\partial w}{\partial t} + \frac{\partial^2}{\partial x^2}\!\left( EI\, \frac{\partial^2 w}{\partial x^2} \right) = f(x,t)
$$

**Boundary conditions** (clamped root, free tip):

$$
w(0,t) = 0,\qquad w_x(0,t) = 0,\qquad EI\,w_{xx}(L,t) = 0,\qquad \bigl(EI\,w_{xx}\bigr)_x(L,t) = 0 \ \ (\text{or a prescribed tip load})
$$

**Crack interface at $x = x_c$**, modelled as a rotational spring: displacement, moment, and shear are continuous, and the slope jumps by

$$
EI\, w_{xx}(x_c,t) = k(t)\,\bigl[\, w_x(x_c^+,t) - w_x(x_c^-,t) \,\bigr],
\qquad
k(t) =
\begin{cases}
k_c, & \text{crack open } (\text{moment opens the cracked face}) \\
k_{\text{closed}} \to \infty, & \text{crack closed}
\end{cases}
$$

**Initial conditions:** $w(x,0) = w_0(x)$ and $w_t(x,0) = v_0(x)$.

**Parameters and ranges** *(TBD; to be justified in the report)*: $L$, $EI$, $\rho A$, damping $c$, crack location $x_c/L \in (0,1)$, non-dimensional crack stiffness $k_c L/EI$, and the forcing amplitude and frequency.

### Inverse problem (stiffness identification)

Given tip data $w_{\text{data}}(L, t_j)$, find the parameters $\theta = (k_c, \dots)$ that minimize

$$
R(\theta) = \sum_j \bigl[\, w_h(L, t_j; \theta) - w_{\text{data}}(L, t_j) \,\bigr]^2 ,
$$

where $w_h$ is our numerical solution. We solve this by shooting, with a Newton or secant update on $\theta$ in which every iteration runs a full forward IBVP solve.

---

## 2. Method *(planned; derivation goes in the report)*

- **Space:** a semi-discretization of the fourth-order operator (finite differences or Hermite-cubic finite elements, *TBD*). The crack is handled as an internal rotational-spring interface, which gives a semi-discrete system $M\ddot{\mathbf{w}} + C\dot{\mathbf{w}} + K(\mathbf{w})\,\mathbf{w} = \mathbf{f}(t)$ where $K$ switches between $K_{\text{open}}$ and $K_{\text{closed}}$.
- **Time:** an implicit time integrator written from scratch (e.g. Newmark-β average acceleration or a trapezoidal scheme on the first-order system, *TBD*). The choice is justified by stiffness: the beam's highest spatial mode makes explicit schemes impractically restrictive in $\Delta t$.
- **Non-smoothness:** detect open/closed switches inside each step, then either sub-step or locate the switching event so that the order of accuracy is kept.
- **Algebraic solves:** each time step's linear or nonlinear system may be solved with `scipy.sparse.linalg.spsolve` or `scipy.optimize.fsolve`. As the brief requires, **no** outside time integrator (`solve_ivp` etc.) or method-of-lines package is used to advance the solution.

The report will cover accuracy, stability, and cost, and derive the method's error and stability properties in the course framework.

---

## 3. Verification plan

| Check | What it confirms |
|---|---|
| Spatial and temporal convergence against a fine-grid / small-$\Delta t$ reference | Expected rates of convergence |
| Intact beam ($k_c \to \infty$) against the analytical cantilever modes and frequencies | Correct equations in the linear limit |
| Always-open crack (linear) against the analytical cracked-beam frequency equation | Correct crack interface model |
| Energy balance with $c = 0$, $f = 0$ | Conservation, and that switching is handled correctly |
| Method of manufactured solutions *(optional)* | Correct discretization of every term |
| Identification on synthetic data with known $k_c$ (with and without noise) | Correct inverse solver |

From these we choose the $\Delta x$ and $\Delta t$ that are accurate enough for the results studies.

---

## 4. Repository layout *(proposed)*

```
.
├── src/                 # numerical method (pure functions, no plotting)
│   ├── beam.py          #   spatial discretization, crack interface, M/C/K assembly
│   ├── integrator.py    #   from-scratch time marcher with switch handling
│   └── identify.py      #   shooting / parameter identification
├── studies/             # scripts that use src/
│   ├── convergence.py   #   space and time convergence studies
│   ├── validation.py    #   comparison against analytical limits and energy checks
│   └── results.py       #   figures that answer the premise questions
├── figures/             # generated figures used in the report
├── report/              # LaTeX source of the report (submitted as PDF)
└── README.md
```

## 5. Reproducing the results *(TBD)*

```bash
pip install -r requirements.txt
python studies/convergence.py
python studies/validation.py
python studies/results.py
```

Each script writes its figures to `figures/`, and those figures are the ones used in the report.

---

## Contributions *(TBD)*

| Member | Primary rubric items | Approx. % |
|---|---|---|
| | | |

Every member contributes meaningfully to at least one of: premise, method, implementation, results.

## Acknowledgments: use of generative AI *(TBD)*

A summary of how generative AI was used across ideation, method selection, implementation and testing, and figure generation will go here and in the report.
