"""
Kalman Filter + RTS Smoother with log-likelihood tuning of the noise parameters:
Fluorescent Protein Maturation Delay (1-step model)

km, kb, kd and alpha are fixed at their calibrated (experimental) values.
The noise parameters that have no calibration experiment (qI, qM, qu, sigma_F) are chosen
by maximising the log-likelihood of the forward-pass innovations:

    log L = -1/2 * sum_n [ log(2*pi*S_n) + y_n^2 / S_n ]

    y_n = z_n - H x_{n|n-1}          (innovation: measurement minus prediction)
    S_n = H P_{n|n-1} H^T + R        (variance the filter predicted for y_n)
"""

import inspect
from datetime import datetime
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.optimize import minimize


# 1. True parameters (used only to generate the synthetic data)
km_true = 0.01
kb_true = 0.03
kd_true = 0.01
alpha_true = 2.0
sigma_F_true = 1.0 # standard deviation of the noise actually added to the measurements


def u_true(t):
    """True gene expression signal u(t), continuous in t (min).
    Only the first uncommented `return` line is used (and shown on the figure)."""
    # return 0.5 + 6 * t**4 / (150**4 + t**4) * (1 + 0.5 * np.sin(2*np.pi*t/120))
    return 5 + 3 * np.sin(0.2* t)
    # return 5 + 3 * np.sin(2*np.pi*t/120) + 1.5*np.sin((2*np.pi*t/15)+5)


# Measurement sampling
dt = 1.0 # Time between successive measurements (min)
n_steps = 500 # Number of measurements (run length = n_steps * dt)


# 2. Calibrated parameters (fixed: determined experimentally, NOT tuned here)
km = 0.01
kb = 0.03
kd = 0.01
alpha = 2.0 # Obtained by binomial partitioning method from Jan

a = km + kd
b = kb + kd


# 3. Noise parameters: the ones in tuned_names are tuned by log-likelihood, the rest stay fixed
# at init_values. Initial guesses (the values used in kalman_filter_testing.py) are the optimiser's
# starting point. Each is searched in log10 space between the bounds, as they can span many orders
# of magnitude.
#
# qI and qM are fixed by default: I and M follow the ODEs, so their process noise should be ~0.
# If they are tuned too, the likelihood can explain the wiggles in the fluorescence as noise in M
# (large qM) instead of changes in u (qu -> 0), which fits the data well but leaves u flat.
param_names = ["qI", "qM", "qu", "sigma_F"]
tuned_names = ["qu", "sigma_F"] # add "qI", "qM" here to tune them too
init_values = {"qI": 1e-4, "qM": 1e-4, "qu": 1.0, "sigma_F": 1.0}
log10_bounds = {"qI": (-10, 1), "qM": (-10, 1), "qu": (-6, 2), "sigma_F": (-3, 1)}
# True values for the table ("-" where the synthetic data has no equivalent: u is not a random walk)
true_values = {"qI": "0", "qM": "0", "qu": "-", "sigma_F": f"{sigma_F_true:g}"}

# Initial state
x0 = [0.0, 0.0, 5.0]  # initial guess for [I, M, u]
P0_var = 1e4          # initial variance on each state (huge, as we have no idea)

# The first innovations mostly reflect the huge P0, not the noise parameters, so leave them out of log L
n_burn = 10


# 4. Hard-coded F from solving ODEs via Laplace.
# u(t) is modelled as random walk (all action is from process noise qu not F)
eps = 1e-10  # guards against division by zero if a == b (degenerate case)

if abs(a - b) < eps:
    F11 = np.exp(-a * dt)
    F13 = (1 - np.exp(-a * dt)) / a
    F21 = km * dt * np.exp(-a * dt)
    F22 = np.exp(-b * dt)
    F23 = (km / a) * ((1 - np.exp(-b * dt)) / b - dt * np.exp(-a * dt))
else:
    F11 = np.exp(-a * dt)
    F13 = (1 - np.exp(-a * dt)) / a
    F21 = km * (np.exp(-a * dt) - np.exp(-b * dt)) / (b - a)
    F22 = np.exp(-b * dt)
    F23 = (km / a) * ((1 - np.exp(-b * dt)) / b - (np.exp(-a * dt) - np.exp(-b * dt)) / (b - a))

F = np.array([
    [F11, 0,   F13],
    [F21, F22, F23],
    [0,   0,   1  ],
])


# 5. Defining H and A
# F_obs = alpha*M + noise
H = np.array([[0, alpha, 0]])

# dx/dt = Ax
A = np.array([
    [-a, 0,  1],
    [km, -b, 0],
    [0,  0,  0],
])
n = A.shape[0]

# Sanity check: confirm hard-coded F matches expm(A*dt)
print("Max difference between hard-coded F and expm(A*dt):",
      np.max(np.abs(F - expm(A * dt)))) # Elemental differences


# 6. Q via Van Loan (a function now, as Q changes with the tuned process noises)
def process_noise_Q(qI, qM, qu):
    Qc = np.diag([qI, qM, qu])
    Mblock = np.block([[-A, Qc], [np.zeros((n, n)), A.T]]) * dt
    expM = expm(Mblock)
    return F @ expM[:n, n:]


# 7. Synthetic data generation (will be replaced by real data)
# Integrate the true 1-step ODEs continuously from I = M = 0, then sample
# fluorescence every dt and add measurement noise.
def true_ode(t, y):
    I, M = y
    dIdt = u_true(t) - (km_true + kd_true) * I
    dMdt = km_true * I - (kb_true + kd_true) * M
    return [dIdt, dMdt]


t = np.arange(n_steps) * dt # measurement times
# max_step stops the solver stepping over fast features of u(t)
sol = solve_ivp(true_ode, (0, t[-1]), [0.0, 0.0], method="RK45",
                dense_output=True, rtol=1e-8, atol=1e-10, max_step=dt / 4)

true_I, true_M = sol.sol(t) # true states at the measurement times
true_u = u_true(t)

# Fine time grid, only for drawing the continuous true curves
t_fine = np.linspace(0, t[-1], 20 * n_steps)
true_I_fine, true_M_fine = sol.sol(t_fine)
true_u_fine = u_true(t_fine)

seed = 12
np.random.seed(seed)
z_n = alpha_true * true_M + np.random.normal(0, sigma_F_true, size=n_steps)


# 8. Forward pass: Kalman filter, also recording innovations y_n and their variances S_n
def kalman_forward(z_n, qI, qM, qu, sigma_F):
    Q = process_noise_Q(qI, qM, qu)
    R = np.array([[sigma_F**2]]) # 1x1 array for measurement noise since only fluorescence is measured

    # Iteration Zero: initialize, then predict (no known input to add)
    x = np.array(x0, dtype=float).reshape(3, 1)
    P = np.diag([P0_var] * 3).astype(float)
    x = F @ x
    P = F @ P @ F.T + Q

    N = len(z_n)
    x_est_all = np.zeros((N, 3))      # x_{n|n}: filtered (posterior) estimates
    P_est_all = np.zeros((N, 3, 3))   # P_{n|n}
    x_pred_all = np.zeros((N, 3))     # x_{n|n-1}: predicted (prior) estimates
    P_pred_all = np.zeros((N, 3, 3))  # P_{n|n-1}
    innov = np.zeros(N)               # y_n
    S_all = np.zeros(N)               # S_n
    x_pred_all[0] = x.flatten()
    P_pred_all[0] = P

    I3 = np.eye(3)
    for n_i in range(N):
        z = np.array([[z_n[n_i]]])

        # Update
        y = z - H @ x # Innovation
        S = H @ P @ H.T + R # Innovation variance
        K = P @ H.T @ np.linalg.inv(S) # Kalman Gain
        x = x + K @ y # State Update
        P = (I3 - K @ H) @ P @ (I3 - K @ H).T + K @ R @ K.T # Covariance Update (Joseph form)

        innov[n_i] = y[0, 0]
        S_all[n_i] = S[0, 0]
        x_est_all[n_i] = x.flatten()
        P_est_all[n_i] = P

        # Predict
        if n_i < N - 1:
            x = F @ x  # State Extrapolation
            P = F @ P @ F.T + Q # Covariance Extrapolation
            x_pred_all[n_i + 1] = x.flatten()
            P_pred_all[n_i + 1] = P

    return x_est_all, P_est_all, x_pred_all, P_pred_all, innov, S_all


def log_likelihood(innov, S_all):
    """Gaussian log-likelihood of the innovations, skipping the first n_burn."""
    y, S = innov[n_burn:], S_all[n_burn:]
    return -0.5 * np.sum(np.log(2 * np.pi * S) + y**2 / S)


# 9. Backward pass: RTS smoother
# Starts from the last step (smoothed == filtered there, as there is no future
# data) and works backwards using the smoother gain
#   C_n = P_{n|n} F^T (P_{n+1|n})^{-1}
def rts_smoother(x_est_all, P_est_all, x_pred_all, P_pred_all):
    N = len(x_est_all)
    x_smooth_all = np.zeros((N, 3))     # x_{n|N}
    P_smooth_all = np.zeros((N, 3, 3))  # P_{n|N}
    x_smooth_all[-1] = x_est_all[-1]
    P_smooth_all[-1] = P_est_all[-1]

    for n_i in range(N - 2, -1, -1):
        P_filt_n = P_est_all[n_i]
        P_pred_np1 = P_pred_all[n_i + 1]

        # Solve instead of explicitly inverting P_pred_np1, for numerical stability
        C_n = np.linalg.solve(P_pred_np1.T, (P_filt_n @ F.T).T).T

        x_smooth_all[n_i] = x_est_all[n_i] + C_n @ (x_smooth_all[n_i + 1] - x_pred_all[n_i + 1])
        P_smooth_all[n_i] = P_filt_n + C_n @ (P_smooth_all[n_i + 1] - P_pred_np1) @ C_n.T

    return x_smooth_all, P_smooth_all


def run_filter_and_smoother(params):
    """params: dict of the tuned parameters.
    Returns filtered states, smoothed states, smoothed standard deviations (n, 3), log L."""
    x_est, P_est, x_pred, P_pred, innov, S_all = kalman_forward(z_n, *(params[p] for p in param_names))
    x_smooth, P_smooth = rts_smoother(x_est, P_est, x_pred, P_pred)
    # Standard deviation of each smoothed state: sqrt of the diagonal of P_{n|N}
    sd_smooth = np.sqrt(np.clip(np.diagonal(P_smooth, axis1=1, axis2=2), 0, None))
    return x_est, x_smooth, sd_smooth, log_likelihood(innov, S_all)


# 10. Maximise log L over the noise parameters (in log10 space)
def neg_log_likelihood(log10_theta):
    """log10_theta: log10 values of the tuned parameters, in the order of tuned_names."""
    params = dict(init_values) # untuned parameters stay at their fixed values
    params.update(zip(tuned_names, 10.0 ** np.asarray(log10_theta)))
    innov, S_all = kalman_forward(z_n, *(params[p] for p in param_names))[4:]
    return -log_likelihood(innov, S_all)


# The likelihood can be very flat in some directions, so a single local search can stall.
# Start from the initial guesses plus a few random points; keep the best.
n_starts = 6
rng = np.random.default_rng(0)
bounds_list = [log10_bounds[p] for p in tuned_names]
starts = [np.log10([init_values[p] for p in tuned_names])]
starts += [np.array([rng.uniform(lo, hi) for lo, hi in bounds_list]) for _ in range(n_starts - 1)]

opt = None
total_runs = 0
for start in starts:
    res = minimize(neg_log_likelihood, start, method="L-BFGS-B", bounds=bounds_list)
    total_runs += res.nfev
    if opt is None or res.fun < opt.fun:
        opt = res
opt_values = dict(init_values)
opt_values.update(zip(tuned_names, 10.0 ** opt.x))
# Flag any tuned parameter that ended on a search bound (its best value may lie beyond it)
at_bound = {p: p in tuned_names and min(abs(np.log10(opt_values[p]) - b) for b in log10_bounds[p]) < 1e-3
            for p in param_names}

print(f"\nOptimiser: best of {n_starts} starts: {opt.message}  ({total_runs} filter runs in total)")
print(f"{'Parameter':<10} {'True':>8} {'Initial':>10} {'Optimised':>12}")
for p in param_names:
    flag = "  (at search bound)" if at_bound[p] else ("  (fixed)" if p not in tuned_names else "")
    print(f"{p:<10} {true_values[p]:>8} {init_values[p]:10.3g} {opt_values[p]:12.4g}{flag}")


# 11. Filter + smoother with the initial guesses and with the optimised values
x_est_init, x_smooth_init, _, logL_init = run_filter_and_smoother(init_values)
x_est_opt, x_smooth_opt, sd_smooth_opt, logL_opt = run_filter_and_smoother(opt_values)
print(f"\nlog L: initial = {logL_init:.2f}, optimised = {logL_opt:.2f}")

I_est, M_est, u_est = x_est_opt.T
I_smooth, M_smooth, u_smooth = x_smooth_opt.T

# 95% confidence bands for the smoothed states (optimised parameters): estimate +- 1.96 * sd.
# They ignore the uncertainty in the fitted qu and sigma_F themselves, so are slightly too narrow.
z95 = 1.96
I_sd, M_sd, u_sd = sd_smooth_opt.T


# 12. RMSE vs ground truth (at the measurement times), initial vs optimised
def rmse(est, true):
    return np.sqrt(np.mean((est - true) ** 2))


rmse_results = {}  # name -> (filt. initial, smth. initial, filt. optimised, smth. optimised)
print(f"\n{'RMSE':<14} {'Filt. init':>10} {'Smth. init':>10} {'Filt. opt':>10} {'Smth. opt':>10}")
for name, col, scale, true in [
    ("Fluorescence", 1, alpha, alpha_true * true_M),
    ("I", 0, 1.0, true_I),
    ("M", 1, 1.0, true_M),
    ("u", 2, 1.0, true_u),
]:
    rmse_results[name] = tuple(rmse(scale * est[:, col], true)
                               for est in (x_est_init, x_smooth_init, x_est_opt, x_smooth_opt))
    print(f"{name:<14} " + " ".join(f"{v:10.4f}" for v in rmse_results[name]))

# Coverage: fraction of time points where the truth lies inside the smoother's 95% band.
# Close to 95% means the band is honest; much lower means the filter is overconfident.
print(f"\n{'95% coverage':<14} {'Smth. opt':>10}")
for name, smooth, sd, true in [
    ("Fluorescence", alpha * M_smooth, alpha * M_sd, alpha_true * true_M),
    ("I", I_smooth, I_sd, true_I),
    ("M", M_smooth, M_sd, true_M),
    ("u", u_smooth, u_sd, true_u),
]:
    print(f"{name:<14} {np.mean(np.abs(smooth - true) <= z95 * sd):10.1%}")


# 13. Likelihood profiles: vary one tuned parameter, the others held at the optimum.
# Delta log L = log L - log L_opt. Values above -1.92 lie inside an approximate 95% confidence
# interval for that parameter (chi-squared, 1 degree of freedom).
# log10 range of each profile: full search range for qI and qM (to show where they stop mattering),
# +-2 decades around the optimum for qu and +-0.3 for sigma_F (their profiles are sharp)
half_width = {"qI": None, "qM": None, "qu": 2.0, "sigma_F": 0.3}
n_profile = 61
ci_threshold = -1.92
profiles = {}   # name -> (values, delta log L)
ci_text = {p: "-" for p in param_names}  # name -> approximate 95% range, as text for the tables
for i, p in enumerate(tuned_names):
    lo, hi = log10_bounds[p]
    if half_width[p] is not None:
        lo, hi = max(opt.x[i] - half_width[p], lo), min(opt.x[i] + half_width[p], hi)
    grid = np.linspace(lo, hi, n_profile)
    dlogL = np.zeros(n_profile)
    for j, g in enumerate(grid):
        theta = opt.x.copy()
        theta[i] = g
        dlogL[j] = -neg_log_likelihood(theta) - logL_opt
    profiles[p] = (10.0 ** grid, dlogL)

    # 95% range: the grid points with Delta log L above the threshold. If the profile is still
    # above it at an end of the grid, the data do not bound the parameter on that side.
    inside = np.where(dlogL >= ci_threshold)[0]
    lo_open, hi_open = inside[0] == 0, inside[-1] == n_profile - 1
    lo_val, hi_val = 10.0 ** grid[inside[0]], 10.0 ** grid[inside[-1]]
    if lo_open and hi_open:
        ci_text[p] = "not identified"
    elif lo_open:
        ci_text[p] = f"< {hi_val:.2g}"
    elif hi_open:
        ci_text[p] = f"> {lo_val:.2g}"
    else:
        ci_text[p] = f"{lo_val:.3g} to {hi_val:.3g}"

print(f"\n{'Parameter':<10} {'approx. 95% range (profile)':>30}")
for p in tuned_names:
    print(f"{p:<10} {ci_text[p]:>30}")


# 14. Plotting: optimised filter and smoother vs ground truth, plus the likelihood profiles
# Layout: 2x2 grid of state plots with a column of likelihood profiles beside them,
# and a full-width row of tables underneath.
fig = plt.figure(figsize=(22, 15))
gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 0.8])
axes = np.array([[fig.add_subplot(gs[r, c]) for c in range(2)] for r in range(2)])

# Fluorescence: measured vs. reconstructed (alpha * M)
ax = axes[0, 0]
ax.scatter(t, z_n, c='gray', s=15, alpha=0.5, label='Noisy fluorescence measurements')
ax.plot(t_fine, alpha_true * true_M_fine, 'g--', lw=1.5, label='True fluorescence (alpha_true * M_true)')
ax.plot(t, alpha * M_est, 'b-', lw=1.5, alpha=0.7, label='Filtered (alpha * M_est)')
ax.plot(t, alpha * M_smooth, 'r-', lw=1.5, label='Smoothed (alpha * M_smooth)')
ax.fill_between(t, alpha * (M_smooth - z95 * M_sd), alpha * (M_smooth + z95 * M_sd),
                color='r', alpha=0.2, label='95% CI on true fluorescence (smoothed)')
ax.set_xlabel('Time (min)')
ax.set_ylabel('Fluorescence')
ax.set_title('Fluorescence: measured vs. reconstructed (optimised)')
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

# Immature protein I(t)
ax = axes[0, 1]
ax.plot(t_fine, true_I_fine, 'g--', lw=1.5, label='True I(t)')
ax.plot(t, I_est, 'b-', lw=1.5, alpha=0.7, label='Filtered I(t)')
ax.plot(t, I_smooth, 'r-', lw=1.5, label='Smoothed I(t)')
ax.fill_between(t, I_smooth - z95 * I_sd, I_smooth + z95 * I_sd, color='r', alpha=0.2, label='95% CI (smoothed)')
ax.set_xlabel('Time (min)')
ax.set_ylabel('Immature protein I')
ax.set_title('Immature protein pool (optimised)')
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

# Mature protein M(t)
ax = axes[1, 0]
ax.plot(t_fine, true_M_fine, 'g--', lw=1.5, label='True M(t)')
ax.plot(t, M_est, 'b-', lw=1.5, alpha=0.7, label='Filtered M(t)')
ax.plot(t, M_smooth, 'r-', lw=1.5, label='Smoothed M(t)')
ax.fill_between(t, M_smooth - z95 * M_sd, M_smooth + z95 * M_sd, color='r', alpha=0.2, label='95% CI (smoothed)')
ax.set_xlabel('Time (min)')
ax.set_ylabel('Mature protein M')
ax.set_title('Mature protein pool (optimised)')
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

# Reconstructed synthesis rate u(t) -- the actual scientific target.
# The smoothed u with the initial guesses is shown too, to see what the tuning changed.
ax = axes[1, 1]
ax.plot(t_fine, true_u_fine, 'g--', lw=1.5, label='True u(t) (gene expression)')
ax.plot(t, u_est, 'b-', lw=1.5, alpha=0.7, label='Filtered u(t)')
ax.plot(t, u_smooth, 'r-', lw=1.5, label='Smoothed u(t)')
ax.fill_between(t, u_smooth - z95 * u_sd, u_smooth + z95 * u_sd, color='r', alpha=0.2, label='95% CI (smoothed)')
ax.plot(t, x_smooth_init[:, 2], color='orange', ls=':', lw=1.5, label='Smoothed u(t), initial guesses')
ax.set_xlabel('Time (min)')
ax.set_ylabel('Synthesis rate u')
ax.set_title('Reconstructed gene expression rate (optimised)')
ax.legend(fontsize=8)
ax.grid(alpha=0.3)


def plot_profile(ax, p, color):
    """Draw the likelihood profile of parameter p, marking its optimum and initial guess."""
    vals, dlogL = profiles[p]
    ax.plot(vals, dlogL, '-', color=color, lw=1.5,
            label=f'{p}: optimum {opt_values[p]:.3g}, 95% {ci_text[p]}')
    ax.plot(opt_values[p], 0, 'o', color=color, ms=7)
    ax.axvline(init_values[p], color=color, ls=':', lw=1)


ylim_bottom = -30 # profiles fall steeply; this keeps the region near the optimum readable


def finish_profile_axes(ax, xlabel, title):
    ax.axhline(ci_threshold, color='k', ls='--', lw=1, label=f'95% CI threshold ({ci_threshold})')
    ax.set_xscale('log')
    ax.set_ylim(ylim_bottom, 3)
    ax.set_xlabel(xlabel)
    ax.set_ylabel('Δ log L (vs optimum)')
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)


# Process noise profiles (whichever of qI, qM, qu are tuned) on one shared log axis
ax = fig.add_subplot(gs[0, 2])
for p, color in [("qI", "tab:purple"), ("qM", "tab:brown"), ("qu", "tab:red")]:
    if p in profiles:
        plot_profile(ax, p, color)
fixed_q = [f"{p} = {init_values[p]:g}" for p in ("qI", "qM", "qu") if p not in tuned_names]
finish_profile_axes(ax, 'Process noise value',
                    'Likelihood profiles: process noise\n(dots: optimum, dotted lines: initial guesses)'
                    + (f"\nFixed: {', '.join(fixed_q)}" if fixed_q else ""))

# Measurement noise profile (sigma_F), with the true value marked
ax = fig.add_subplot(gs[1, 2])
if "sigma_F" in profiles:
    plot_profile(ax, "sigma_F", "tab:blue")
ax.axvline(sigma_F_true, color='g', ls='--', lw=1.5, label=f'True sigma_F = {sigma_F_true:g}')
finish_profile_axes(ax, 'sigma_F (measurement noise SD)',
                    'Likelihood profile: measurement noise\n(dot: optimum, dotted line: initial guess)'
                    + ("" if "sigma_F" in tuned_names else f"\nFixed: sigma_F = {init_values['sigma_F']:g}"))


# 15. Tables of design choices and results (bottom row of the figure)
def draw_table(ax, title, col_labels, rows, col_widths, height=1.0, top=1.0):
    """Draw a simple table in `ax`, with its top edge at `top` and taking `height` of the axes.
    Pass title=None to skip setting the axes title. Returns the table."""
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=12, fontweight="bold")
    tab = ax.table(cellText=rows, colLabels=col_labels, loc="upper center",
                   cellLoc="center", colWidths=list(col_widths),
                   bbox=[0, top - height, 1, height])
    tab.auto_set_font_size(False)
    tab.set_fontsize(9)
    for (r, c), cell in tab.get_celld().items():
        if r == 0:
            cell.set_facecolor("#d9d9d9")
            cell.set_text_props(fontweight="bold")
    return tab


# The return line of u_true, so the table records which signal generated the data
u_true_expr = next(line.strip()[len("return "):]
                   for line in inspect.getsource(u_true).splitlines()
                   if line.strip().startswith("return"))
# Make it read like maths: drop "np.", write pi as π, powers as ^ and drop multiplication signs
u_true_expr = (u_true_expr.replace("np.", "").replace("pi", "π").replace("**", "^")
               .replace(" * ", " ").replace("*", ""))

# (setting, true value, initial filter value, optimised filter value, 95% range); "-" where not applicable
labels = {"qI": "qI (process noise)", "qM": "qM (process noise)",
          "qu": "qu (process noise)", "sigma_F": "sigma_F (meas. noise SD)"}
design_rows = [
    ("km (maturation)",  f"{km_true:g}",    f"{km:g}",    "fixed (calib.)", "-"),
    ("kb (bleaching)",   f"{kb_true:g}",    f"{kb:g}",    "fixed (calib.)", "-"),
    ("kd (degradation)", f"{kd_true:g}",    f"{kd:g}",    "fixed (calib.)", "-"),
    ("alpha (scaling)",  f"{alpha_true:g}", f"{alpha:g}", "fixed (calib.)", "-"),
] + [
    (labels[p], true_values[p], f"{init_values[p]:g}",
     (f"{opt_values[p]:.3g}" + (" (bound)" if at_bound[p] else "")) if p in tuned_names else "fixed",
     ci_text[p])
    for p in param_names
] + [
    ("log L",            "-",               f"{logL_init:.1f}", f"{logL_opt:.1f}", "-"),
]

# (setting, true value, filter value) for the run settings
run_rows = [
    ("Initial [I, M, u]",       "[0, 0, u(0)]", str([f"{v:g}" for v in x0]).replace("'", "")),
    ("Initial variance P0",     "-",            f"{P0_var:g}"),
    ("Burn-in steps (not in log L)", "-",       f"{n_burn}"),
    ("dt (min)",                f"{dt:g}",      f"{dt:g}"),
    ("n_steps",                 f"{n_steps}",   f"{n_steps}"),
    ("Random seed",             f"{seed}",      "-"),
]

# Tables sit side by side in the bottom row; every table uses the same row height
table_gs = gs[2, :].subgridspec(1, 3, width_ratios=[1.45, 1, 1.15], wspace=0.08)
row_h = 0.95 / (len(design_rows) + 1)

ax_design = fig.add_subplot(table_gs[0])
tab = draw_table(ax_design, "Parameters",
                 ["Parameter", "True", "Initial", "Optimised", "95% range"],
                 [list(r) for r in design_rows], col_widths=(0.3, 0.13, 0.15, 0.2, 0.22),
                 height=row_h * (len(design_rows) + 1), top=0.95)
# Highlight the tuned parameters' optimised values
for i, p in enumerate(param_names, start=5):
    if p not in tuned_names:
        continue
    tab[i, 3].set_facecolor("#cfe8ff")
    tab[i, 3].set_text_props(fontweight="bold")

ax_run = fig.add_subplot(table_gs[1])
draw_table(ax_run, "Run settings", ["Setting", "True", "Filter"],
           [list(r) for r in run_rows], col_widths=(0.46, 0.27, 0.27),
           height=row_h * (len(run_rows) + 1), top=0.85)
# True u(t) as a standalone equation between the title and the table
u_label = f"True u(t) = {u_true_expr}"
ax_run.text(0.5, 0.92, u_label, transform=ax_run.transAxes,
            ha="center", va="center", fontsize=10 if len(u_label) <= 45 else 8)

ax_results = fig.add_subplot(table_gs[2])
draw_table(ax_results, "RMSE vs ground truth",
           ["Quantity", "Filt. initial", "Smth. initial", "Filt. optimised", "Smth. optimised"],
           [[name] + [f"{v:.4f}" for v in vals] for name, vals in rmse_results.items()],
           col_widths=(0.2, 0.18, 0.18, 0.22, 0.22),
           height=row_h * (len(rmse_results) + 1), top=0.95)

plt.tight_layout()

# Save to the Figures folder next to this script (works from any working directory).
# The filename records the optimised noise values so runs don't overwrite each other.
fig_dir = Path(__file__).resolve().parent / "Figures"
fig_dir.mkdir(exist_ok=True)
# Timestamp keeps every run, even when only u_true or the rate constants change.
# It goes first so that sorting the Figures folder by name sorts it by date.
run_time = datetime.now().strftime("%Y%m%d_%H%M%S")
fig_path = fig_dir / (f"{run_time}_kalman_loglik_results_qu{opt_values['qu']:.3g}"
                      f"_qI{opt_values['qI']:.3g}_qM{opt_values['qM']:.3g}"
                      f"_sigmaF{opt_values['sigma_F']:.3g}.png")
fig.savefig(fig_path, dpi=300, bbox_inches="tight")
print(f"\nFigure saved to {fig_path}")


plt.show()
