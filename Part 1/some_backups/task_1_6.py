import glob
import os
import numpy as np
import matplotlib.pyplot as plt
from some_backups.thermal_analysis import analyse_dataset, fit_D, gamma_fit, phase_fit, x_0, start_log, stop_log, finish_plot

data_folder = 'Task 1.6 data'   # folder holding ALL the task 1.6 .csv files (repeats and different periods, any file names)
n_skip_periods = 0              # periods to drop at the start of each dataset (transients)
output_dir = 'task_1_6_output'  # results.txt, summary.csv and the plots (.png) are saved here

start_log(os.path.join(output_dir, 'results.txt'))   # everything printed below is also written to results.txt

# ====================
# 1. Analyse every file once (no printing / plots), group the results by period
# ====================
paths = sorted(glob.glob(data_folder + '/*.csv'))
print(f'{len(paths)} files found')

by_period = {}
for path in paths:
    res = analyse_dataset(path, n_skip_periods=n_skip_periods, verbose=False, show_plots=False)
    by_period.setdefault(res['period'], []).append(res)

# ====================
# 2. For each period: combine the repeats, estimate the noise, get D
# ====================
summary = []   # rows of [period, D_gamma, err, D_phase, err]
per_thermistor = []   # rows of [period, thermistor, x, gamma, err, phase lag, err]
fig_g, ax_g = plt.subplots()
fig_p, ax_p = plt.subplots()

for period in sorted(by_period):
    repeats = by_period[period]
    n = len(repeats)
    omega = repeats[0]['omega']
    x_array = repeats[0]['x_array']

    A_all = np.array([r['amplitudes'] for r in repeats])                          # shape (n_repeats, n_thermistors)
    phi_all = np.angle(np.exp(1j * np.array([r['phases'] for r in repeats])))     # wrapped to (-pi, pi]

    print(f'\n=== period {period} s ({n} repeats) ===')
    if n > 1:
        # The absolute amplitude and phase of a run depend on things that are common to ALL thermistors and differ
        # between runs (the drive phase at t=0, the exact drive power). That is not noise in what we use: gamma_i = A_i/A_0
        # and the lag phi_i - phi_0 cancel it. So the noise is measured on gamma_i and the lag directly, run by run.
        gamma_all = A_all / A_all[:, [0]]                                          # gamma_i of each repeat
        lag_all = np.unwrap(phi_all, axis=1) - np.unwrap(phi_all, axis=1)[:, [0]]  # phase lag of each repeat, relative to thermistor 0

        # NOISE LEVEL: scatter between identical repeats = noise on ONE measurement
        sgamma_single = gamma_all.std(axis=0, ddof=1)
        slag_single = lag_all.std(axis=0, ddof=1)
        sA_single = A_all.std(axis=0, ddof=1)                                      # (for information: absolute amplitude noise)
        sphi_single = np.angle(np.exp(1j * (phi_all - np.angle(np.mean(np.exp(1j * phi_all), axis=0))))).std(axis=0, ddof=1)

        print('noise on one measurement:')
        print('  sigma_gamma     =', np.array2string(sgamma_single, precision=5)) # s.d. of gamma over the repeats per thermistor
        print('  sigma_phase_lag =', np.array2string(slag_single, precision=5), 'rad') # s.d. of phase lag over the repeats per thermistor
        print('  (absolute, for information: sigma_A =', np.array2string(sA_single, precision=5)) # 
        print('   sigma_phi =', np.array2string(sphi_single, precision=3), 'rad -> large and equal for all thermistors = the run-to-run start phase)')
        fit_err_A = np.mean([r['sigma_amplitudes'] for r in repeats], axis=0)
        print('  repeat scatter / fit error (sigma_A):', np.array2string(sA_single / fit_err_A, precision=1)) # sigma A divided by error from curve_fit

        # uncertainty on the MEAN of n repeats. Passing gamma (with A_0 = 1, no error) and the lag (with phi_0 = 0, no error) to fit_D
        # makes it use these noise levels as they are, with no shared-thermistor-0 correlation added on top
        A = gamma_all.mean(axis=0)
        sA = np.r_[0, sgamma_single[1:] / np.sqrt(n)]
        phi = lag_all.mean(axis=0)
        sphi = np.r_[0, slag_single[1:] / np.sqrt(n)]
    else:
        print(f'period {period} s: only 1 file, falling back on the fit errors (these underestimate the noise)')
        A = repeats[0]['amplitudes']
        phi = repeats[0]['phases']
        sA = repeats[0]['sigma_amplitudes']
        sphi = repeats[0]['sigma_phases']

    # D with the uncertainties propagated through gamma, lag and the fits
    out = fit_D(x_array, omega, A, sA, phi, sphi, verbose=True, show_plots=False)
    summary.append([period, out['D_gamma'], out['D_gamma_err'], out['D_phase'], out['D_phase_err']])

    # plots: gamma and phase lag against distance for every period
    gamma_err = out['gamma_errors']
    lag_err = out['phase_lag_errors']
    for i in range(len(x_array)):
        per_thermistor.append([period, i, x_array[i], out['gamma'][i], gamma_err[i], out['phase_lags'][i], lag_err[i]])
    xs = np.linspace(x_0, x_array[-1], 100)
    ax_g.errorbar(x_array, out['gamma'], yerr=gamma_err, fmt='o', label=f'{period} s')
    ax_g.plot(xs, gamma_fit(xs, omega, out['D_gamma']), '--', color=ax_g.lines[-1].get_color())
    ax_p.errorbar(x_array, out['phase_lags'], yerr=lag_err, fmt='o', label=f'{period} s')
    ax_p.plot(xs, phase_fit(xs, omega, out['D_phase']), '--', color=ax_p.lines[-1].get_color())

ax_g.set(title='Amplitude transmission factor against distance', xlabel='x / m', ylabel='gamma')
ax_p.set(title='Phase lag against distance', xlabel='x / m', ylabel='phase lag / rad')
for ax in (ax_g, ax_p):
    ax.legend()
    ax.grid()
plt.figure(fig_g.number); finish_plot(output_dir, 'gamma_vs_distance.png', show_plots=False)
plt.figure(fig_p.number); finish_plot(output_dir, 'phase_lag_vs_distance.png', show_plots=False)

# ====================
# 3. D against period, for both methods
# ====================
summary = np.array(summary)
fig_d, ax_d = plt.subplots()
ax_d.errorbar(summary[:, 0], summary[:, 1], yerr=summary[:, 2], fmt='o', label='attenuation')
ax_d.errorbar(summary[:, 0], summary[:, 3], yerr=summary[:, 4], fmt='s', label='phase lag')
ax_d.set(title='Thermal diffusivity against period', xlabel='period / s', ylabel='D / m^2 s^-1')
ax_d.legend()
ax_d.grid()
finish_plot(output_dir, 'D_vs_period.png', show_plots=True)

np.savetxt(os.path.join(output_dir, 'summary.csv'), summary, fmt='%.6g', delimiter=',',
           header='period/s,D_attenuation,err_attenuation,D_phase,err_phase', comments='')
np.savetxt(os.path.join(output_dir, 'gamma_and_phase_lags.csv'), np.array(per_thermistor), fmt='%.6g', delimiter=',',
           header='period/s,thermistor,x/m,gamma,gamma_err,phase_lag/rad,phase_lag_err/rad', comments='')
stop_log()
print(f'Results and plots saved in {output_dir}/')
