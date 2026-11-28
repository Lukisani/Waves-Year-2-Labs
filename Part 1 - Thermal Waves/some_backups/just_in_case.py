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


def fit_func(t, x, omega, T_0, C, D, phi_0):
    # Fit function for thermal waves
    '''
    t is independent variable
    x, omega are fixed
    T_0, C, D, phi_0 are parameters to vary
    '''
    k = np.sqrt(omega/(2*D))
    y = T_0 + C * np.e**(-1 * k*x)  *  np.sin(k*x - omega*t + phi_0)
    return y


def extract(optimal_params_array): # unpacks params from array
    # === extract params ===
    T_0 = optimal_params_array[0]
    C = optimal_params_array[1]
    D = optimal_params_array[2]
    phi_0 = optimal_params_array[3]

    return T_0, C, D, phi_0


t = timestamp
y_array = [] # stores y values for each thermistor in array
for i in range(len(thermistor_temperatures[0])):
     y_array.append(thermistor_temperatures[:, i])


def fit_thermistor(t, y_n, x_n, omega):
     # Find optimal fit parameters for a single thermistor at position x with fixed omega

      # Initial guesses for [T_0, C, D, phi_0]
      params_initial =      [30, 1, 3e-5, 0]
      bounds =             ([0, 0, 1e-8, -np.inf],[np.inf, np.inf, np.inf, np.inf]) # ([Lower limits], [Upper limits])

      '''
      t independent variable
      y_n dependent variable
      x_n, omega fixed
      the rest are free to vary
      '''
      optimal_params, pcov = sci.optimize.curve_fit(lambda t, T_0, C, D, phi_0: fit_func(t, x_n, omega, T_0, C, D, phi_0), t, y_n, params_initial, bounds=bounds)
      return [optimal_params, pcov] # returns array row for thermistor_fits


x_array = np.arange(len(thermistor_temperatures[0]))*.005 + .003 # x positions of all thermistors

# make 2-D array with n_thermistor rows of columns [optimal_parameters_n, pcov_n]
# optimal_parameters_n is a 1-D array of optimal values for parameters (same form as params_initial)
# pcov_n is a 2-D covariance matrix of the parameters
thermistor_fit_parameters = []

for i in range(len(x_array)):
     # Loop to store curve_fit outputs in 2-D array
     current_y = y_array[i]
     current_x = x_array[i]

     thermistor_fit_parameters.append(fit_thermistor(t, current_y, current_x, omega)) # Structure of thermistor_fit_parameters: [index of thermistor row][0=optimal_params, 1=pcov]

# === Calculate fits ===
y_fits_array = [] # 1-D array holding thermistor fits of each thermistor trace
for i in range(len(thermistor_fit_parameters)):
     T_0, C, D, phi_0 = extract(thermistor_fit_parameters[i][0]) # Extract optimal fit parameters
     y_fit = fit_func(t, x_array[i], omega, T_0, C, D, phi_0)
     y_fits_array.append(y_fit)

     
opt = [fit[0] for fit in thermistor_fit_parameters] # Put all rows of optimal fit parameters in 2-D array for easier coding

print('== Fit parameters for each thermistor ==')
# print('[t_0, C, omega, D, phi_0]')
for i in range(len(opt)):
      print(f'Thermistor {i}: [T_0={opt[i][0]:.5g} C={opt[i][1]:.5g}  D={opt[i][2]:.5g} phi_0={opt[i][3]:.5g}]')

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

def extract_amplitudes(opt_params, thermistor_num):
    T_0, C, D, phi_0 = extract(opt_params)
    amplitude = C * np.e**(-1 * np.sqrt(omega / (2*D))  * (x_0 + thermistor_num*x_spacing))
    return amplitude

thermistor_amplitudes = [] # array to hold amplitudes of each thermistor fit
for i in range(len(opt)):
      thermistor_amplitudes.append(extract_amplitudes(opt[i], i))

amplitude_transmission_factors = [np.float64(1)] # there will be 7 more entries as everything is compared to thermistor 0
for i in range(1, 8):
      amplitude_transmission_factors.append(thermistor_amplitudes[i]/ thermistor_amplitudes[0])
# amplitude_transmission_factors = np.abs(amplitude_transmission_factors) # makes all gammas positive


print()
print('=== Amplitude transmission factors ===')
for i in range(len(amplitude_transmission_factors)):
      print(f'gamma_{i} = {amplitude_transmission_factors[i]}')



def gamma_fit(delta_d, omega, D):
      gamma = np.e**(-1 * np.sqrt(omega / (2*D)) * (delta_d - x_0))
      return gamma

# for following case we are interested in thermistors 0 and 3, and omega = .1 * 2*np.pi
# so we keep omega fixed while varying D when finding fit parameters

# intial guesses for gamma fit function
gamma_initial = [3e-5] # [D]

optimal_gamma, p_cov_gamma = sci.optimize.curve_fit(
      lambda x, D : gamma_fit(x, omega, D),
      x_array, 
      amplitude_transmission_factors, 
      p0=gamma_initial,
      bounds=(1e-8, np.inf) # making sure D stays positive
)

y_gamma_fit = gamma_fit(x_array, omega, optimal_gamma[0])

print(f'Estimate for D = {optimal_gamma[0]:.4e} +/- {np.sqrt(p_cov_gamma[0, 0]):.1e}')

plt.plot(x_array, amplitude_transmission_factors, label='raw data')
plt.plot(x_array, y_gamma_fit, label='gamma_fit', linestyle='--')
plt.title('Amplitude transmission factors against x_array')
plt.show()

