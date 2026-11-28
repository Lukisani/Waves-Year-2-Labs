import os
import numpy as np
from some_backups.thermal_analysis import analyse_dataset, x_spacing, start_log, stop_log

path = 'Task 1.5 data_1.csv'
output_dir = 'task_1_5_output'   # results.txt and the plots (.png) are saved here

start_log(os.path.join(output_dir, 'results.txt'))   # everything printed below is also written to results.txt
print(f'Analysing {path}')

# Everything for one datafile: fits, gamma, phase lags, and D from the full fits across all thermistors (1.5b-d)
res = analyse_dataset(path, output_dir=output_dir)

# 1.5a: just thermistors 0 and i (here i = 3), straight from the formulas of Task 1.3c
i = 3
distance = i * x_spacing
gamma_i = res['gamma'][i]
lag_i = res['phase_lags'][i]
D_from_gamma = res['omega'] * distance**2 / (2 * np.log(gamma_i)**2)
D_from_lag = res['omega'] * distance**2 / (2 * lag_i**2)

print()
print(f'== Thermistors 0 and {i} only ==')
print(f'gamma_{i} = {gamma_i:.4f},  phase lag = {lag_i:.4f} rad')
print(f'D from attenuation = {D_from_gamma:.4e},  D from phase lag = {D_from_lag:.4e}')

stop_log()
print(f'Results and plots saved in {output_dir}/')
