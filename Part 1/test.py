import pandas as pd
import numpy as np

path = 'Task 1.5 data_1.csv'

def load_dataset(path):
   import re
   data = pd.read_csv(path, header=3)
   timestamp = data.iloc[:, 0].to_numpy()
   output_voltage = data.iloc[:, 1].to_numpy()
   output_current = data.iloc[:, 2].to_numpy()
   thermistor_temperatures = data.iloc[:, 3:].to_numpy()

   with open(path) as f:
      comments = re.search(r"Comments: (.*)$", open(path).read(), re.MULTILINE)[1]

   return timestamp, output_voltage, output_current, thermistor_temperatures, comments

timestamp, output_voltage, output_current, thermistor_temperatures, comments = (
	load_dataset(path)
)

# def findIndex(array, element):
#    i = 0
#    found = False
#    while i < len(array) and not found:
#       if array[i] == element:
#          found = True
#       else:
#          i += 1
#    return i

# comment_info = comments.split()
# period_index = findIndex(comment_info, 'period')
# print(comment_info[period_index])
# print(comment_info[period_index + 1])

n = len(thermistor_temperatures[0])
arr = np.arange(n)
x = arr*.005 + .003
print(x)