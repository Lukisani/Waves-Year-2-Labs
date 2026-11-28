import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import glob
from pathlib import Path

input_folder = 'Task 2.3 data_input'
output_folder = 'Task 2.3 data_output'
folder_path = Path(input_folder)
# file_path = 'TASK23-1.csv'
# path = folder_path + '/' + file_path
i = 1
for path in  folder_path.glob('*.csv'):
    time, c1, c2, c3 = np.loadtxt(path, dtype=float, delimiter=',', skiprows=1, unpack=True)

    plt.subplot(5,1, i)
    plt.plot(time, c1, label='Ch1')
    plt.plot(time, c2, label='Ch2')
    plt.plot(time, c3, label='Ch3')
    if i < 5:
        plt.xticks([])
    i += 1

plt.legend()
plt.savefig(output_folder +'/preliminary plot.pdf')
plt.show()