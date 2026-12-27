"""
Kalman Filter + RTS Smoother: Fluorescent Protein Maturation Delay (1-step model)
"""

import inspect
from datetime import datetime
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.signal import find_peaks
from scipy.signal.windows import flattop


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


# 2. Calibrated parameters assumed by the filter (would be obtained from least squares optimisation)
km = 0.01
kb = 0.03
kd = 0.01
alpha = 2.0 # Obtained by binomial partitioning method from Jan

# Process Noise
qI = 1e-4
qM = 1e-4
qu = 1.0
# Large qu: the model expects u to be able to jump by a large amount between measurements, purely from this noise term.
# Small qu: the model is saying u is expected to barely move between measurements.

sigma_F = 1.0 # the filter's assumed standard deviation of measurement noise
R = np.array([[sigma_F**2]]) # 1x1 array for measurement noise since only fluorescence is measured

a = km + kd
b = kb + kd


# 3. Hard-coded F from solving ODEs via Laplace.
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


# 4. Defining H and Qc
# F_obs = alpha*M + noise
H = np.array([[0, alpha, 0]])

# dx/dt = Ax
A = np.array([
    [-a, 0,  1],
    [km, -b, 0],
    [0,  0,  0],
])

Qc = np.diag([qI, qM, qu])


# 5. Q via Van Loan
n = A.shape[0]
Mblock = np.block([[-A, Qc], [np.zeros((n, n)), A.T]]) * dt
expM = expm(Mblock)
Q = F @ expM[:n, n:]

# Sanity check: confirm hard-coded F matches expm(A*dt)
F_check = expm(A * dt)
print("Max difference between hard-coded F and expm(A*dt):",
      np.max(np.abs(F - F_check))) # Elemental differences


# 6. Synthetic data generation (will be replaced by real data)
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


# 7. Iteration Zero: initialize, then predict (no known input to add)
x0 = [0.0, 0.0, 5.0]  # initial guess for [I, M, u]
P0_var = 1e4          # initial variance on each state (huge, as we have no idea)
x = np.array(x0).reshape(3, 1)
P = np.diag([P0_var] * 3).astype(float)

x = F @ x
P = F @ P @ F.T + Q


# 8. Forward pass: Kalman filter, iterations 1..N
x_est_all = np.zeros((n_steps, 3))      # x_{n|n}: filtered (posterior) estimates
P_est_all = np.zeros((n_steps, 3, 3))   # P_{n|n}
x_pred_all = np.zeros((n_steps, 3))     # x_{n|n-1}: predicted (prior) estimates
P_pred_all = np.zeros((n_steps, 3, 3))  # P_{n|n-1}
x_pred_all[0] = x.flatten()
P_pred_all[0] = P

I3 = np.eye(3)
for n_i in range(n_steps):
    z = np.array([[z_n[n_i]]])

    # Update
    K = P @ H.T @ np.linalg.inv(H @ P @ H.T + R) # Kalman Gain
    x = x + K @ (z - H @ x) # State Update
    P = (I3 - K @ H) @ P @ (I3 - K @ H).T + K @ R @ K.T # Covariance Update (Joseph form)

    x_est_all[n_i] = x.flatten()
    P_est_all[n_i] = P

    # Predict
    if n_i < n_steps - 1:
        x = F @ x  # State Extrapolation
        P = F @ P @ F.T + Q # Covariance Extrapolation
        x_pred_all[n_i + 1] = x.flatten()
        P_pred_all[n_i + 1] = P

I_est, M_est, u_est = x_est_all[:, 0], x_est_all[:, 1], x_est_all[:, 2]


# 9. Backward pass: RTS smoother
# Starts from the last step (smoothed == filtered there, as there is no future
# data) and works backwards using the smoother gain
#   C_n = P_{n|n} F^T (P_{n+1|n})^{-1}
x_smooth_all = np.zeros((n_steps, 3))   # x_{n|N}
P_smooth_all = np.zeros((n_steps, 3, 3))  # P_{n|N}
x_smooth_all[-1] = x_est_all[-1]
P_smooth_all[-1] = P_est_all[-1]

for n_i in range(n_steps - 2, -1, -1):
    P_filt_n = P_est_all[n_i]
    P_pred_np1 = P_pred_all[n_i + 1]

    # Solve instead of explicitly inverting P_pred_np1, for numerical stability
    C_n = np.linalg.solve(P_pred_np1.T, (P_filt_n @ F.T).T).T

    x_smooth_all[n_i] = x_est_all[n_i] + C_n @ (x_smooth_all[n_i + 1] - x_pred_all[n_i + 1])
    P_smooth_all[n_i] = P_filt_n + C_n @ (P_smooth_all[n_i + 1] - P_pred_np1) @ C_n.T

I_smooth, M_smooth, u_smooth = x_smooth_all[:, 0], x_smooth_all[:, 1], x_smooth_all[:, 2]

# 95% confidence bands for the smoothed states: estimate +- 1.96 * sqrt(P_{n|N}[k, k]).
# P_{n|N} is the smoother's posterior covariance, so sd_smooth[:, k] is its standard deviation
# for state k (I, M, u) given ALL the data. Only valid if the model and Q, R are correct.
z95 = 1.96
sd_smooth = np.sqrt(np.clip(np.diagonal(P_smooth_all, axis1=1, axis2=2), 0, None))  # (n_steps, 3)
I_sd, M_sd, u_sd = sd_smooth[:, 0], sd_smooth[:, 1], sd_smooth[:, 2]


# 10. Results table and RMSE vs ground truth (at the measurement times)
print(f"{'n':>3} {'measured F':>12} {'filt. I':>10} {'filt. M':>10} {'filt. u':>10} "
      f"{'smth. I':>10} {'smth. M':>10} {'smth. u':>10}")
for n_i in range(n_steps):
    print(f"{n_i+1:3d} {z_n[n_i]:12.2f} {I_est[n_i]:10.3f} {M_est[n_i]:10.3f} {u_est[n_i]:10.3f} "
          f"{I_smooth[n_i]:10.3f} {M_smooth[n_i]:10.3f} {u_smooth[n_i]:10.3f}")


def rmse(est, true):
    return np.sqrt(np.mean((est - true) ** 2))


rmse_results = {}  # name -> (filtered RMSE, smoothed RMSE); also used in the figure table
print(f"\n{'RMSE':<14} {'Filtered':>10} {'Smoothed':>10}")
for name, filt, smooth, true in [
    ("Fluorescence", alpha * M_est, alpha * M_smooth, alpha_true * true_M),
    ("I", I_est, I_smooth, true_I),
    ("M", M_est, M_smooth, true_M),
    ("u", u_est, u_smooth, true_u),
]:
    rmse_results[name] = (rmse(filt, true), rmse(smooth, true))
    print(f"{name:<14} {rmse_results[name][0]:10.4f} {rmse_results[name][1]:10.4f}")

# Coverage: fraction of time points where the truth lies inside the smoother's 95% band.
# Close to 95% means the band is honest; much lower means the filter is overconfident
# (e.g. qu too small, or the random-walk model for u does not match the true u).
print(f"\n{'95% coverage':<14} {'Smoothed':>10}")
for name, smooth, sd, true in [
    ("Fluorescence", alpha * M_smooth, alpha * M_sd, alpha_true * true_M),
    ("I", I_smooth, I_sd, true_I),
    ("M", M_smooth, M_sd, true_M),
    ("u", u_smooth, u_sd, true_u),
]:
    print(f"{name:<14} {np.mean(np.abs(smooth - true) <= z95 * sd):10.1%}")


# 10b. Signal vs noise for each sine component of u_true
# A sine in u with amplitude A_u and angular frequency w appears in the fluorescence with amplitude
#   A_u * |G(iw)|,  where  |G(iw)| = alpha*km / sqrt((w^2 + a^2)(w^2 + b^2))
# If this is below sigma_F, that component is buried in the measurement noise.
def gain(omega):
    """|G(i*omega)|: fluorescence amplitude per unit amplitude of u at angular frequency omega."""
    return alpha * km / np.sqrt((omega**2 + a**2) * (omega**2 + b**2))


# Find the components (A_u, omega) of u_true with an FFT. Assumes u_true is a constant plus sines.
# A long window gives fine frequency resolution; the flat-top window keeps the amplitudes accurate.
fft_dt = dt / 4
n_fft = 2**22                                  # ~1e6 min of u_true
u_fft = u_true(np.arange(n_fft) * fft_dt)
win = flattop(n_fft)
spectrum = np.abs(np.fft.rfft((u_fft - u_fft.mean()) * win)) * 2 / win.sum()  # sine amplitudes
freqs = np.fft.rfftfreq(n_fft, fft_dt)                                         # cycles/min

u_components = []  # (omega, A_u, A_u * |G|), sorted by frequency
if spectrum.max() > 1e-9:  # skip if u_true is constant
    peaks, _ = find_peaks(spectrum, height=0.01 * spectrum.max(), distance=10)
    for p in sorted(peaks, key=lambda i: -spectrum[i])[:6]:  # at most the 6 largest
        omega = 2 * np.pi * freqs[p]
        u_components.append((omega, spectrum[p], spectrum[p] * gain(omega)))
    u_components.sort()

print(f"\n{'Period (min)':>12} {'omega':>8} {'A_u':>6} {'A_u*|G|':>8}   (sigma_F = {sigma_F:g})")
for omega, A_u, wiggle in u_components:
    flag = "  BELOW NOISE" if wiggle < sigma_F else ""
    print(f"{2 * np.pi / omega:12.1f} {omega:8.4f} {A_u:6.2f} {wiggle:8.3f}{flag}")


# 10c. Resolution limit: the fastest change in u that maturation and noise let through
# A sine in u of amplitude A_u and angular frequency omega is recoverable if its wiggle in F,
# A_u * |G(i omega)|, is at least a detection threshold T. Two choices of T:
#   cautious:   T = sigma_F               (wiggle visible by eye in a single trace)
#   optimistic: T = 2 sigma_F / sqrt(N)   (noise floor of an N-point amplitude spectrum;
#                                          assumes a steady sine lasting the whole run)
# With g = alpha*km*A_u/T, the condition A_u*|G| >= T becomes (omega^2 + a^2)(omega^2 + b^2) <= g^2,
# a quadratic in omega^2 whose positive root is
#   omega_max^2 = ( -(a^2 + b^2) + sqrt((a^2 - b^2)^2 + 4 g^2) ) / 2      (needs g > a*b)
#   omega_max  ~= sqrt(g) = sqrt(alpha*km*A_u/T)   when omega_max >> a, b  (kb, kd then drop out)
# Sampling adds a hard limit: omega < pi/dt (Nyquist).
A_u_ref = None  # amplitude of the change in u to resolve; None = largest sine component of u_true


def omega_max(A_u, T):
    """Fastest recoverable angular frequency (rad/min) for a sine of amplitude A_u in u,
    given detection threshold T in fluorescence units. 0 if even a constant change of size A_u
    is below T (g <= a*b)."""
    g = alpha * km * A_u / T
    if g <= a * b:
        return 0.0
    return np.sqrt((-(a**2 + b**2) + np.sqrt((a**2 - b**2)**2 + 4 * g**2)) / 2)


if A_u_ref is not None:
    A_u_res = A_u_ref
else:
    A_u_res = max((A_u for _, A_u, _ in u_components), default=1.0)
omega_nyquist = np.pi / dt

resolution_rows = []  # one row per threshold, also used in the figure
print(f"\nResolution limit for a change of amplitude A_u = {A_u_res:.3g} in u "
      f"(alpha = {alpha:g}, km = {km:g}, a = {a:g}, b = {b:g}, Nyquist = pi/dt = {omega_nyquist:.3g} rad/min)")
print(f"{'Threshold':<11} {'T':>26} {'g':>8} {'omega_max':>10} {'~sqrt(g)':>9} {'Period (min)':>13}  Limited by")
# (name, T formula for the figure, T formula for the console, which may not print Greek letters, T)
for name, T_formula, T_ascii, T in [("Cautious", "σ_F", "sigma_F", sigma_F),
                                    ("Optimistic", "2σ_F/√N", "2*sigma_F/sqrt(N)", 2 * sigma_F / np.sqrt(n_steps))]:
    g = alpha * km * A_u_res / T
    w = omega_max(A_u_res, T)
    w_eff = min(w, omega_nyquist)
    period = 2 * np.pi / w_eff if w_eff > 0 else np.inf
    limit = "sampling (Nyquist)" if w > omega_nyquist else ("nothing recoverable" if w == 0 else "maturation + noise")
    resolution_rows.append([name, f"{T_formula} = {T:.3g}", f"{g:.3g}", f"{w:.3g}",
                            f"{np.sqrt(g):.3g}", f"{period:.1f}", limit])
    print(f"{name:<11} {T_ascii + ' = ' + f'{T:.3g}':>26} {g:8.3g} {w:10.3g} {np.sqrt(g):9.3g} "
          f"{period:13.1f}  {limit}")

# Sampling limit: with one measurement every dt, nothing faster than omega = pi/dt (period 2*dt)
# can be resolved, however bright the signal or low the noise.
resolution_rows.append(["Nyquist", f"- (dt = {dt:g} min)", "-", f"π/dt = {omega_nyquist:.3g}", "-",
                        f"2dt = {2 * np.pi / omega_nyquist:.1f}", "sampling interval"])
print(f"{'Nyquist':<11} {'-':>26} {'-':>8} {omega_nyquist:10.3g} {'-':>9} "
      f"{2 * np.pi / omega_nyquist:13.1f}  sampling interval (omega = pi/dt)")


# 11. Plotting: filtered and smoothed vs ground truth
# True curves are drawn on the fine grid (continuous); estimates exist only at the measurement times.
# Layout: 2x2 grid of plots, plus a right-hand column holding the settings/results tables,
# and a full-width strip underneath for the resolution limit.
fig = plt.figure(figsize=(21, 13.5))
gs = fig.add_gridspec(3, 3, width_ratios=[1, 1, 0.72], height_ratios=[1, 1, 0.42])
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
ax.set_title('Fluorescence: measured vs. reconstructed')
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
ax.set_title('Mature protein pool')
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
ax.set_title('Immature protein pool')
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

# Reconstructed synthesis rate u(t) -- the actual scientific target
ax = axes[1, 1]
ax.plot(t_fine, true_u_fine, 'g--', lw=1.5, label='True u(t) (gene expression)')
ax.plot(t, u_est, 'b-', lw=1.5, alpha=0.7, label='Filtered u(t)')
ax.plot(t, u_smooth, 'r-', lw=1.5, label='Smoothed u(t)')
ax.fill_between(t, u_smooth - z95 * u_sd, u_smooth + z95 * u_sd, color='r', alpha=0.2, label='95% CI (smoothed)')
ax.set_xlabel('Time (min)')
ax.set_ylabel('Synthesis rate u')
ax.set_title('Reconstructed gene expression rate (the target)')
ax.legend(fontsize=8)
ax.grid(alpha=0.3)


# 12. Tables of design choices and results (right-hand column of the figure)
def draw_table(ax, title, col_labels, rows, height=1.0, top=1.0, col_widths=(0.44, 0.32, 0.24)):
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

# (setting, true value, value assumed by the filter); "-" where not applicable
design_rows = [
    ("km (maturation)",         f"{km_true:g}",      f"{km:g}"),
    ("kb (bleaching)",          f"{kb_true:g}",      f"{kb:g}"),
    ("kd (degradation)",        f"{kd_true:g}",      f"{kd:g}"),
    ("alpha (scaling)",         f"{alpha_true:g}",   f"{alpha:g}"),
    ("sigma_F (meas. noise SD)", f"{sigma_F_true:g}", f"{sigma_F:g}"),
    ("qI (process noise)",      "0",                 f"{qI:g}"),
    ("qM (process noise)",      "0",                 f"{qM:g}"),
    ("qu (process noise)",      "-",                 f"{qu:g}"),
    ("Initial [I, M, u]",       "[0, 0, u(0)]",      str([f"{v:g}" for v in x0]).replace("'", "")),
    ("Initial variance P0",     "-",                 f"{P0_var:g}"),
    ("dt (min)",                f"{dt:g}",           f"{dt:g}"),
    ("n_steps",                 f"{n_steps}",        f"{n_steps}"),
    ("Random seed",             f"{seed}",           "-"),
]


ax_design = fig.add_subplot(gs[0, 2])
draw_table(ax_design, "Design choices", ["Setting", "True", "Filter"],
           [list(r) for r in design_rows], height=0.9, top=0.9)
# True u(t) as a standalone equation between the title and the table
u_label = f"True u(t) = {u_true_expr}"
ax_design.text(0.5, 0.95, u_label, transform=ax_design.transAxes,
               ha="center", va="center", fontsize=10 if len(u_label) <= 60 else 8)

ax_results = fig.add_subplot(gs[1, 2])
draw_table(ax_results, "RMSE vs ground truth", ["Quantity", "Filtered", "Smoothed"],
           [[name, f"{f:.4f}", f"{s:.4f}"] for name, (f, s) in rmse_results.items()],
           height=0.4)

# Signal vs noise table under the RMSE table; red where the component is below the noise
ax_results.text(0.5, 0.5, "Signal vs noise:  A_u · αkm / √((ω²+a²)(ω²+b²))  vs  σ_F",
                transform=ax_results.transAxes, ha="center", va="center",
                fontsize=11, fontweight="bold")
if u_components:
    snr_rows = [[f"{2 * np.pi / w:.1f}", f"{w:.4f}", f"{A_u:.2f}", f"{wig:.3f}"]
                for w, A_u, wig in u_components]
    snr_tab = draw_table(ax_results, None,
                         ["Period (min)", "ω (rad/min)", "A_u", f"Wiggle in F (σ_F = {sigma_F:g})"],
                         snr_rows, height=min(0.08 * (len(snr_rows) + 1), 0.42), top=0.44,
                         col_widths=(0.2, 0.22, 0.16, 0.42))
    for i, (_, _, wig) in enumerate(u_components, start=1):
        if wig < sigma_F:
            cell = snr_tab[i, 3]
            cell.set_facecolor("#ff9999")
            cell.set_text_props(color="#a00000", fontweight="bold")
else:
    ax_results.text(0.5, 0.38, "u(t) has no oscillating components",
                    transform=ax_results.transAxes, ha="center", fontsize=9)

# Resolution limit table (cautious, optimistic and the Nyquist sampling limit) across the bottom strip
ax_res = fig.add_subplot(gs[2, :])
draw_table(ax_res, None,
           ["Threshold", "T", "g", "ω_max (rad/min)", "≈ √g", "Shortest period (min)", "Limited by"],
           resolution_rows, height=0.6, top=0.8,
           col_widths=(0.14, 0.15, 0.08, 0.14, 0.08, 0.17, 0.24))
plt.tight_layout()

# Save to the Figures folder next to this script (works from any working directory).
# The filename records the noise settings so runs with different values don't overwrite each other.
fig_dir = Path(__file__).resolve().parent / "Figures"
fig_dir.mkdir(exist_ok=True)
# Timestamp keeps every run, even when only u_true or the rate constants change.
# It goes first so that sorting the Figures folder by name sorts it by date.
run_time = datetime.now().strftime("%Y%m%d_%H%M%S")
fig_path = fig_dir / f"{run_time}_kalman_results_qu{qu:g}_qI{qI:g}_qM{qM:g}_sigmaF{sigma_F:g}.png"
fig.savefig(fig_path, dpi=300, bbox_inches="tight")


plt.show()
