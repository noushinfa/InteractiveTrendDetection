import numpy as np
import pandas as pd


df = pd.read_csv("results\\ALL4_df_node_degreee.csv")#, names=['CustID', 'Name']
node_degrees_list = df["node_degree"].tolist()
std_node_degree = np.std(node_degrees_list)
mean_node_degree = np.mean(node_degrees_list)
print(std_node_degree)
print(mean_node_degree)


import matplotlib.pyplot as plt

n = len(df.index)
Range = np.amax(node_degrees_list) - np.amin(node_degrees_list)
Number_of_intervals =  int(round(np.sqrt(n)))
Width_of_intervals =  int(round(Range / Number_of_intervals))
print("n: {}\nRange: {}\nNumber Of Intervals/bins: {}\nWidth of Intervals: {}".format(n,Range,Number_of_intervals,Width_of_intervals))
myBins = []
startPoint = 0
for i in range(0,Number_of_intervals):
    myBins.append(startPoint)
    startPoint = startPoint + Width_of_intervals + 1
print(myBins)


x = node_degrees_list

#plt.hist(x, bins=myBins)
plt.figure(figsize=(14,7)) # Make it 14x7 inch
plt.style.use('seaborn-whitegrid') # nice and clean grid
plt.hist(x, bins=myBins, facecolor = 'yellowgreen', edgecolor='#169acf', linewidth=0.5)
plt.title('Nodes Degree Distribution')
plt.xlabel('Node Degree Bins')
plt.ylabel('Frequency')
plt.show()

