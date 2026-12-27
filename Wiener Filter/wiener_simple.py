"""
How fast can u(t) change before it can no longer be recovered from the fluorescence?

This file answers the question twice and compares the answers:
    - in theory   (the Wiener result)
    - in practice (simulate data, reconstruct u with the Kalman filter + RTS smoother, measure the error)

Change the parameters below, then run the file. It takes about a minute.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import welch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # so the imports below are found
from Kalman_Filter.Kalman_Filter_Model import run_kalman_1step            # 1-step Kalman filter + RTS smoother
from Maturation_Models import simulate_1step                              # FP ODE model
from Parameter_Identification.bode_plot import transfer_function_1step    # FP transfer function


# ============ PARAMETERS: CHANGE THESE ============
km = 0.01         # maturation rate (1/min)
kb = 0.03         # bleaching rate (1/min)
kd = 0.01         # degradation rate (1/min)
alpha = 2.0       # fluorescence scaling

sigma_F = 1.0     # measurement noise (standard deviation)
dt = 1.0          # time between measurements (min)

q = 30.0          # strength of the fluctuations in u (S_u = q)
bandwidth = 0.5   # fastest frequency present in u (rad/min). Must be bigger than w_max

eps = 0.1         # error we accept (0.1 = 10%)

n_steps = 5000    # number of measurements in each simulated experiment
n_repeats = 6     # number of simulated experiments to average over (more = smoother, but slower)
seed = 1          # change this to get different random signals

# Values to try in step 6
km_values = [0.003, 0.03, 0.1, 0.3]
q_over_r_values = [1, 10, 100, 1000]
# ==================================================


rng = np.random.default_rng(seed)
r = sigma_F**2 * dt          # strength of the measurement noise (S_v = r)
n_cut = 500                  # measurements ignored at each end, where the model and smoother are settling


# ---------- STEP 1: generate the input ----------
def generate_input(q, bandwidth):
    """Random u(t) that contains every frequency up to `bandwidth` equally, and nothing faster.

    u is the change around its average level, so it goes both above and below zero.
    """
    # Use a time grid 10x finer than the measurements, so that u is smooth between them
    dt_fine = dt / 10
    t_fine = np.arange(n_steps * 10) * dt_fine

    # Gaussian white noise. This variance is what makes its spectrum equal to q
    white_noise = rng.normal(0, np.sqrt(q / dt_fine), size=len(t_fine))

    # Limit the bandwidth: go to frequencies, delete the fast ones, come back to time
    spectrum = np.fft.rfft(white_noise)
    frequencies = 2 * np.pi * np.fft.rfftfreq(len(t_fine), dt_fine)
    spectrum[frequencies > bandwidth] = 0
    u_fine = np.fft.irfft(spectrum, len(t_fine))
    return t_fine, u_fine


# ---------- STEP 2: simulate the fluorescence ----------
def simulate_fluorescence(t_fine, u_fine, km):
    """Passes u(t) through the existing FP ODE, then adds measurement noise."""
    t = np.arange(n_steps) * dt    # measurement times

    # The ODE solver asks for u at any time, so give it a function that looks u up
    params = {"u": lambda time: np.interp(time, t_fine, u_fine),
              "km": km, "kb": kb, "kd": kd, "alpha": alpha}
    F_clean = simulate_1step(t, params, I0=0, M0=0, B0=0)[4]

    # Independent white noise on every measurement
    F_noisy = F_clean + rng.normal(0, sigma_F, size=n_steps)
    return t, F_clean, F_noisy


# ---------- STEP 3: reconstruct the input ----------
def reconstruct_input(F_noisy, km, q):
    """Runs the existing 1-step Kalman filter and returns the RTS-smoothed u.

    The forward Kalman filter only uses past measurements. The RTS smoother then goes backwards
    through the data, so each estimate uses past AND future measurements.
    """
    # qu tells the filter how quickly to expect u to change. This choice makes the filter's
    # assumption about u agree with the true S_u = q at the frequency that matters, w_max.
    # (With the default parameters it gives qu = 1.07, close to the qu = 1 in the Kalman scripts.)
    qu = q * w_max_formula(km, q)**2

    result = run_kalman_1step(F_noisy, {"km": km, "kb": kb, "kd": kd, "alpha": alpha, "dt": dt,
                                        "qI": 1e-4, "qM": 1e-4, "qu": qu, "sigma_F": sigma_F})
    return result["u_smooth"]    # result["u_est"] would be the forward filter only


# ---------- STEP 4: numerical error spectrum ----------
def power_spectrum(x):
    """Strength of x at each frequency (Welch's method: cut x into pieces and average them)."""
    f, S = welch(x, fs=1 / dt, nperseg=1024, detrend=False, return_onesided=False)
    keep = f > 0
    return 2 * np.pi * f[keep], S[keep]    # 2*pi converts cycles/min to rad/min


def simulated_error(km, q, bandwidth):
    """Does steps 1 to 4 `n_repeats` times. Returns frequencies, S_e/S_u, and one example to plot."""
    S_u_all, S_e_all = [], []
    for _ in range(n_repeats):
        t_fine, u_fine = generate_input(q, bandwidth)                      # step 1
        t, F_clean, F_noisy = simulate_fluorescence(t_fine, u_fine, km)    # step 2
        u_smooth = reconstruct_input(F_noisy, km, q)                       # step 3

        # Step 4: the error is the true u minus the reconstructed u, at the measurement times
        u_true = u_fine[::10]
        middle = slice(n_cut, n_steps - n_cut)
        w, S_u = power_spectrum(u_true[middle])
        w, S_e = power_spectrum((u_true - u_smooth)[middle])
        S_u_all.append(S_u)
        S_e_all.append(S_e)

    # Average the spectra over the repeats
    S_u = np.mean(S_u_all, axis=0)
    S_e = np.mean(S_e_all, axis=0)
    w_welch, S_u_welch = w, S_u    # kept for the plot that checks the input

    # Also average neighbouring frequencies, in groups about 10% wide, to smooth out random bumps.
    # Without this, a lucky dip in the error would make w_max look too high.
    # (Frequencies above the bandwidth are left out: u contains nothing there, so S_e/S_u has no meaning.)
    edges = np.geomspace(w[0], 0.97 * bandwidth, int(np.log(0.97 * bandwidth / w[0]) / 0.1) + 1)
    groups = [(w >= low) & (w < high) for low, high in zip(edges[:-1], edges[1:])]
    groups = [g for g in groups if g.any()]    # at low frequency some groups are empty
    w = np.array([w[g].mean() for g in groups])

    # Take the ratio last, after all the averaging
    ratio = np.array([S_e[g].mean() / S_u[g].mean() for g in groups])
    example = {"t": t, "u_true": u_true, "u_smooth": u_smooth, "F_clean": F_clean, "F_noisy": F_noisy,
               "w_welch": w_welch, "S_u_welch": S_u_welch}
    return w, ratio, example


# ---------- STEP 5: theoretical error spectrum ----------
def theoretical_error(w, km, q):
    """The smallest error any linear method could achieve (Wiener): 1 / (1 + SNR)."""
    G = transfer_function_1step(alpha, km, kb, kd).freqresp(w)[1]    # how much of u reaches F
    SNR = np.abs(G)**2 * q / r                                       # |G|^2 S_u / S_v
    return SNR, 1 / (1 + SNR)


# ---------- STEP 6: threshold crossing ----------
def w_max_formula(km, q):
    """Analytical w_max: the exact frequency where the theoretical error equals eps."""
    a = km + kd
    b = kb + kd
    C = alpha**2 * km**2 * q * eps / (r * (1 - eps))
    if C <= a**2 * b**2:
        return np.nan    # the error is above eps at every frequency: nothing can be recovered
    return np.sqrt((np.sqrt((a**2 - b**2)**2 + 4 * C) - (a**2 + b**2)) / 2)


def find_crossing(w, error):
    """Simulated w_max: the highest frequency where the measured error is still within eps."""
    below = np.where(error <= eps)[0]
    if len(below) == 0:
        return np.nan    # never within eps
    i = below[-1]
    if i == len(w) - 1:
        return np.nan    # still within eps at the edge of the band, so there is no crossing to find
    # The crossing is between point i and point i+1, so draw a straight line between them
    # (using logs, because the error curve is close to a straight line on log axes)
    return np.exp(np.interp(np.log(eps), np.log(error[i:i + 2]), np.log(w[i:i + 2])))


def compare(km, q):
    """Repeats the whole experiment for another km or q. Returns the simulated w_max."""
    theory = w_max_formula(km, q)
    if np.isnan(theory):
        print(f"{km:8g} {q / r:8g}   nothing can be recovered")
        return np.nan
    # u must contain frequencies beyond w_max, or there would be no crossing to see
    # (but it cannot go beyond pi/dt, the fastest frequency that the measurements can capture)
    simulated = find_crossing(*simulated_error(km, q, min(2.5 * theory, 0.9 * np.pi / dt))[:2])
    print(f"{km:8g} {q / r:8g} {theory:10.3f} {simulated:10.3f} {100 * (simulated / theory - 1):+10.1f}%", flush=True)
    return simulated


# ==================== RUN IT ====================

# Steps 1 to 6 for the parameters at the top
w_max_theory = w_max_formula(km, q)
if np.isnan(w_max_theory):
    sys.exit("Nothing can be recovered with these parameters. Try a bigger q or a smaller sigma_F.")
if bandwidth >= np.pi / dt:
    sys.exit(f"bandwidth must be below pi/dt = {np.pi / dt:.2f} rad/min.")

w_sim, error_sim, example = simulated_error(km, q, bandwidth)
w_max_sim = find_crossing(w_sim, error_sim)

print(f"Theoretical w_max = {w_max_theory:.3f} rad/min (one cycle every {2 * np.pi / w_max_theory:.1f} min)")
print(f"Simulated w_max   = {w_max_sim:.3f} rad/min")
if np.isnan(w_max_sim):
    print("No crossing was found inside the bandwidth. Try a bigger bandwidth.")

# Check of step 1: the spectrum of u should be q up to the bandwidth, and 0 above it
w_welch, S_u_welch = example["w_welch"], example["S_u_welch"]
print(f"\nAverage S_u below the bandwidth = {S_u_welch[w_welch < 0.95 * bandwidth].mean():.3g} (should be q = {q:g})")
print(f"Average S_u above the bandwidth = {S_u_welch[w_welch > 1.05 * bandwidth].mean():.3g} (should be 0)")

# Step 6: repeat for different km, then for different q/r
print("\n      km      q/r     theory  simulated  difference")
w_max_sim_km = [compare(k, q) for k in km_values]
w_max_sim_qr = [compare(km, x * r) for x in q_over_r_values]


# ==================== PLOTS ====================
fig, ax = plt.subplots(2, 3, figsize=(18, 9))

# Steps 1 and 3: true and reconstructed input (300 min of one experiment)
part = slice(n_cut, n_cut + 300)
ax[0, 0].plot(example["t"][part], example["u_true"][part], label="True u")
ax[0, 0].plot(example["t"][part], example["u_smooth"][part], label="Reconstructed u (RTS smoother)")
ax[0, 0].set(title="Steps 1 and 3: input", xlabel="Time (min)", ylabel="u (change from average)")

# Step 2: fluorescence
ax[0, 1].plot(example["t"][part], example["F_noisy"][part], ".", color="gray", label="With measurement noise")
ax[0, 1].plot(example["t"][part], example["F_clean"][part], label="Without noise")
ax[0, 1].set(title="Step 2: fluorescence", xlabel="Time (min)", ylabel="Fluorescence (change from average)")

# Signal-to-noise ratio
w = np.geomspace(0.001, 10, 500)
SNR, error_theory = theoretical_error(w, km, q)
ax[0, 2].loglog(w, SNR)
ax[0, 2].axhline((1 - eps) / eps, color="gray", ls="--", label=f"SNR needed = {(1 - eps) / eps:.3g}")
ax[0, 2].set(title="Step 5: signal-to-noise ratio", xlabel="Frequency w (rad/min)", ylabel="SNR")

# Steps 4 and 5: error spectrum
ax[1, 0].loglog(w, error_theory, "k--", label="Theory, 1/(1+SNR)")
ax[1, 0].loglog(w_sim, error_sim, label="Simulated (RTS smoother)")
ax[1, 0].axhline(eps, color="gray", ls=":", label=f"Accepted error = {eps:g}")
ax[1, 0].plot(w_max_theory, eps, "ko", mfc="none", ms=12, label=f"Theoretical w_max = {w_max_theory:.3f}")
ax[1, 0].plot(w_max_sim, eps, "ro", label=f"Simulated w_max = {w_max_sim:.3f}")
ax[1, 0].set(title="Steps 4 and 5: error at each frequency", xlabel="Frequency w (rad/min)", ylabel="Error, S_e / S_u")

# Step 6: w_max against km
km_line = np.geomspace(min(km_values + [km]) / 2, max(km_values + [km]) * 2, 100)
ax[1, 1].loglog(km_line, [w_max_formula(k, q) for k in km_line], "k--", label="Theory")
ax[1, 1].plot(km_values, w_max_sim_km, "o", label="Simulated")
ax[1, 1].plot(km, w_max_sim, "ro", label="Simulated, your parameters")
ax[1, 1].set(title="Step 6: changing the maturation rate", xlabel="km (1/min)", ylabel="w_max (rad/min)")

# Step 6: w_max against q/r
qr_line = np.geomspace(min(q_over_r_values + [q / r]) / 2, max(q_over_r_values + [q / r]) * 2, 100)
ax[1, 2].loglog(qr_line, [w_max_formula(km, x * r) for x in qr_line], "k--", label="Theory")
ax[1, 2].plot(q_over_r_values, w_max_sim_qr, "o", label="Simulated")
ax[1, 2].plot(q / r, w_max_sim, "ro", label="Simulated, your parameters")
ax[1, 2].set(title="Step 6: changing q/r (signal strength / noise strength)", xlabel="q/r", ylabel="w_max (rad/min)")

for a in ax.flat:
    a.grid(alpha=0.3)
    a.legend(fontsize=8)

fig.tight_layout()

# Check of step 1: spectrum of the true u, estimated with Welch's method, against the intended one
fig2, ax2 = plt.subplots(figsize=(8, 5))
ax2.plot(w_welch, S_u_welch, label=f"Estimated from u (Welch, average of {n_repeats} experiments)")
ax2.plot([0, bandwidth, bandwidth, np.pi / dt], [q, q, 0, 0], "k--", label=f"Intended: q = {q:g} up to the bandwidth, then 0")
ax2.axvline(bandwidth, color="gray", ls=":", label=f"Bandwidth = {bandwidth:g} rad/min")
ax2.set(title="Check of step 1: spectrum of the input u", xlabel="Frequency w (rad/min)", ylabel="S_u",
        xlim=(0, min(3 * bandwidth, np.pi / dt)), ylim=(-0.05 * q, None))
ax2.grid(alpha=0.3)
ax2.legend(fontsize=8)
fig2.tight_layout()

plt.show()
