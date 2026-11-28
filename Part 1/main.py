import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy as sci

path = 'Task 1.5 data_1.csv'
x_0 = .003
x_spacing = .005


def load_dataset(path):
	import re
	
	data = pd.read_csv(path, header=3)
	timestamp = data.iloc[:, 0].to_numpy()
	output_voltage = data.iloc[:, 1].to_numpy()
	output_current = data.iloc[:, 2].to_numpy()
	thermistor_temperatures = data.iloc[:, 3:].to_numpy()

	comments = re.search(r"Comments: (.*)$", open(path).read(), re.MULTILINE)[1]

	return timestamp, output_voltage, output_current, thermistor_temperatures, comments

timestamp, output_voltage, output_current, thermistor_temperatures, comments = (
	load_dataset(path)
)
# columns of csv file respectively:
# timestamp/s,voltage/V,current/A,thermistor_0/C,thermistor_1/C,thermistor_2/C,thermistor_3/C,thermistor_4/C,thermistor_5/C,thermistor_6/C,thermistor_7/C


def findIndex(array, element):
   # function that returns index of first param <element> in the param <array>
   i = 0
   found = False
   while i < len(array) and not found:
      if array[i] == element:
         found = True
      else:
         i += 1
   return i

# Exctract period of input signal from file
comment_info = comments.split()
period_index = findIndex(comment_info, 'period')
period = int(comment_info[period_index + 1])
# Sub into omega
omega = (1/period) * 2 * np.pi


def fit_func(t, omega, T_0, A, phi):
    # Fit function for a single thermistor: sinusoid at the known drive frequency
    '''
    t is independent variable
    omega is fixed
    T_0, A, phi are parameters to vary
    A is the amplitude, phi is the phase lag (T = A sin(omega t - phi))
    '''
    y = T_0 + A * np.sin(omega*t - phi)
    return y


def extract(optimal_params_array): # unpacks params from array
    # === extract params ===
    T_0 = optimal_params_array[0]
    A = optimal_params_array[1]
    phi = optimal_params_array[2]

    return T_0, A, phi


# Use a whole number of periods (a fractional period biases the sine fit); raise n_skip_periods to drop an initial transient
n_skip_periods = 0
in_window = (timestamp >= n_skip_periods*period) & (timestamp < int(timestamp[-1] // period)*period)
t = timestamp[in_window]

y_array = [] # stores y values for each thermistor in array
for i in range(len(thermistor_temperatures[0])):
     y_array.append(thermistor_temperatures[in_window, i])


def fit_thermistor(t, y_n, omega):
     # Find optimal fit parameters for a single thermistor at position x with fixed omega

      # Initial guesses for [T_0, A, phi]
      params_initial = [y_n.mean(), (y_n.max() - y_n.min()) / 2, 0]
      bounds =             ([-np.inf, 0, -np.inf],[np.inf, np.inf, np.inf]) # ([Lower limits], [Upper limits])

      '''
      t independent variable
      y_n dependent variable
      x_n, omega fixed
      the rest are free to vary
      '''
      optimal_params, pcov = sci.optimize.curve_fit(lambda t, T_0, A, phi: fit_func(t, omega, T_0, A, phi), t, y_n, params_initial, bounds=bounds)
      return [optimal_params, pcov] # returns array row for thermistor_fits


x_array = np.arange(len(thermistor_temperatures[0]))*.005 + .003 # x positions of all thermistors

# make 2-D array with n_thermistor rows of columns [optimal_parameters_n, pcov_n]
# optimal_parameters_n is a 1-D array of optimal values for parameters (same form as params_initial)
# pcov_n is a 2-D covariance matrix of the parameters
thermistor_fit_parameters = []

for i in range(len(x_array)):
     # Loop to store curve_fit outputs in 2-D array
     current_y = y_array[i]

     thermistor_fit_parameters.append(fit_thermistor(t, current_y, omega)) # Structure of thermistor_fit_parameters: [index of thermistor row][0=optimal_params, 1=pcov]

# === Calculate fits ===
y_fits_array = [] # 1-D array holding thermistor fits of each thermistor trace
for i in range(len(thermistor_fit_parameters)):
     T_0, A, phi = extract(thermistor_fit_parameters[i][0]) # Extract optimal fit parameters
     y_fit = fit_func(t, omega, T_0, A, phi)
     y_fits_array.append(y_fit)

     
opt = [fit[0] for fit in thermistor_fit_parameters] # Put all rows of optimal fit parameters in 2-D array for easier coding

print('== Fit parameters for each thermistor ==')
# print('[T_0, A, phi]')
for i in range(len(opt)):
      print(f'Thermistor {i}: [T_0={opt[i][0]:.5g} A={opt[i][1]:.5g}  phi={opt[i][2]:.5g}]')

# === Normal plots ===
for i in range(len(y_array)):
      plt.plot(t, y_array[i], label=f'Therm {i}')


# === Fits ===
for i in range(len(y_fits_array)):
      plt.plot(t, y_fits_array[i], label=f'Therm {i} fit', linestyle='--')


plt.legend()
plt.grid()
plt.title('Thermistor temperatures against time')
plt.show()


# ====================
# Amplitude plots
# ====================

thermistor_amplitudes = [] # array to hold amplitudes of each thermistor fit
sigma_amplitudes = [] # their uncertainties, from the pcov of each fit
thermistor_phases = [] # phase lags of each thermistor fit
sigma_phases = [] # their uncertainties
for i in range(len(opt)):
      thermistor_amplitudes.append(opt[i][1])
      sigma_amplitudes.append(np.sqrt(thermistor_fit_parameters[i][1][1, 1]))
      thermistor_phases.append(opt[i][2])
      sigma_phases.append(np.sqrt(thermistor_fit_parameters[i][1][2, 2]))
sigma_amplitudes = np.array(sigma_amplitudes)
sigma_phases = np.array(sigma_phases)

print()
print('thermistor phases:')
for i in thermistor_phases:
     print(i)

# Phase lag relative to thermistor 0 (unwrap removes any 2*pi jumps between neighbouring thermistors)
phase_lags = np.unwrap(thermistor_phases) - np.unwrap(thermistor_phases)[0]
print()
print('thermistor phases (unwrapped)')
for i in np.unwrap(thermistor_phases):
     print(i)


print('\nphase lags (unwrapped)')
for i in phase_lags:
     print(i)

print()

amplitude_transmission_factors = [np.float64(1)] # there will be 7 more entries as everything is compared to thermistor 0
for i in range(1, 8):
      amplitude_transmission_factors.append(thermistor_amplitudes[i]/ thermistor_amplitudes[0])
# amplitude_transmission_factors = np.abs(amplitude_transmission_factors) # makes all gammas positive


print()
print('=== Amplitude transmission factors ===')
for i in range(len(amplitude_transmission_factors)):
      print(f'gamma_{i} = {amplitude_transmission_factors[i]}')

print()
print('=== Phase lags (relative to thermistor 0) ===')
for i in range(len(phase_lags)):
      lag_err = np.sqrt(sigma_phases[i]**2 + sigma_phases[0]**2) if i > 0 else 0 # error on phi_i - phi_0 (phase lag of thermistor 0 is 0 by definition)
      print(f'phase_lag_{i} = {phase_lags[i]:.5g} +/- {lag_err:.2g} rad')
      

def gamma_fit(delta_d, omega, D):
      gamma = np.e**(-1 * np.sqrt(omega / (2*D)) * (delta_d - x_0))
      return gamma

def phase_fit(delta_d, omega, D):
      return np.sqrt(omega / (2*D)) * (delta_d - x_0)

# for following case we are interested in thermistors 0 and 3, and omega = .1 * 2*np.pi
# so we keep omega fixed while varying D when finding fit parameters

# intial guesses for gamma fit function
gamma_initial = [3e-5] # [D]

# gamma_i = A_i / A_0.  The fits are independent, but every gamma_i shares A_0, so the gammas are
# correlated:  Var(g_i) = g_i^2 (sA_i^2/A_i^2 + sA_0^2/A_0^2),  Cov(g_i, g_j) = g_i g_j sA_0^2/A_0^2.
# gamma_0 = 1 exactly (zero variance, zero residual), so it is left out of the fit.
A = np.array(thermistor_amplitudes)
g = np.array(amplitude_transmission_factors)
gamma_cov = np.outer(g[1:], g[1:]) * (sigma_amplitudes[0] / A[0])**2
gamma_cov[np.diag_indices_from(gamma_cov)] += g[1:]**2 * (sigma_amplitudes[1:] / A[1:])**2

optimal_gamma, p_cov_gamma = sci.optimize.curve_fit(
      lambda x, D : gamma_fit(x, omega, D),
      x_array[1:],
      g[1:],
      p0=gamma_initial,
      sigma=gamma_cov,          # full covariance matrix of the gammas
      absolute_sigma=True,      # treat it as real uncertainties, don't rescale to the scatter
      bounds=(1e-8, np.inf)     # making sure D stays positive
)

resid = g[1:] - gamma_fit(x_array[1:], omega, optimal_gamma[0])
chi2 = resid @ np.linalg.solve(gamma_cov, resid)
dof = len(resid) - 1
print(f'chi^2 = {chi2:.3g} for {dof} d.o.f. (reduced = {chi2/dof:.3g})')

y_gamma_fit = gamma_fit(x_array, omega, optimal_gamma[0])

# debug fit
g_ln = np.log(g)
y_gamma_fit_ln = np.log(y_gamma_fit)

residuals_g = g_ln - y_gamma_fit_ln


D_err_stat = np.sqrt(p_cov_gamma[0, 0])                       # from the propagated fit errors only
D_err = D_err_stat * np.sqrt(max(1, chi2 / dof))               # inflated if the scatter exceeds them
print(f'Estimate for D from attenuation = {optimal_gamma[0]:.4e} +/- {D_err:.1e}  (statistical only: +/- {D_err_stat:.1e})')

plt.plot(x_array, amplitude_transmission_factors, label='raw data')
plt.plot(x_array, y_gamma_fit, label='gamma_fit', linestyle='--')
plt.legend()
plt.title('Amplitude transmission factors against x_array')
plt.grid()
plt.show()



# ====================
# Phase lag fit
# ====================
# lag_i = phi_i - phi_0 shares phi_0 between all points: Var = s_i^2 + s_0^2, Cov = s_0^2.
# lag_0 = 0 exactly, so it is left out of the fit.
phase_cov = np.full((len(phase_lags) - 1, len(phase_lags) - 1), sigma_phases[0]**2)
phase_cov[np.diag_indices_from(phase_cov)] += sigma_phases[1:]**2

optimal_phase, p_cov_phase = sci.optimize.curve_fit(
      lambda x, D : phase_fit(x, omega, D),
      x_array[1:],
      phase_lags[1:],
      p0=gamma_initial,
      sigma=phase_cov,
      absolute_sigma=True,
      bounds=(1e-8, np.inf)
)

resid_phase = phase_lags[1:] - phase_fit(x_array[1:], omega, optimal_phase[0])
chi2_phase = resid_phase @ np.linalg.solve(phase_cov, resid_phase)
print(f'chi^2 = {chi2_phase:.3g} for {dof} d.o.f. (reduced = {chi2_phase/dof:.3g})')

D_err_stat_phase = np.sqrt(p_cov_phase[0, 0])
D_err_phase = D_err_stat_phase * np.sqrt(max(1, chi2_phase / dof))
print(f'Estimate for D from phase lag = {optimal_phase[0]:.4e} +/- {D_err_phase:.1e}  (statistical only: +/- {D_err_stat_phase:.1e})')

plt.plot(x_array, phase_lags, label='raw data')
plt.plot(x_array, phase_fit(x_array, omega, optimal_phase[0]), label='phase_fit', linestyle='--')
plt.legend()
plt.title('Phase lag against x_array')
plt.grid()
plt.show()




# debug plots
plt.subplot(1,2,1)
plt.plot(x_array, residuals_g)
plt.grid()

plt.subplot(1, 2, 2)
plt.plot(x_array, phase_lags - phase_fit(x_array, omega, optimal_phase[0]))
plt.grid()
plt.show()

print()
for i in residuals_g:
     print(i)

print()
for i in phase_lags - phase_fit(x_array, omega, optimal_phase[0]):
     print(i)