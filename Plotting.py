import os
import sys
import sys, json
import numpy as np
import pandas as pd
import Clustering
import readData as rd
from collections import Counter
import TimeSeriesAnalysis
import matplotlib.pyplot as plt
import readJSON as readData
import Plotting









def plot_Trend(Date,trend_values,title):
    # plotting
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(Date, trend_values)
    ax.set_ylabel('smoothed frequency')
    ax.set_title(title, size=18)
    # ax.legend()
    # plt.savefig('myTrends_perTopic\\'+term+ ".png")
    plt.show()

def plot_Trend_from_df_dates(cluster_dates,cluster_name):

    dates4term_list = [i for i in cluster_dates]
    counter_date_freq = Counter(dates4term_list)
    Date = counter_date_freq.keys()
    value = counter_date_freq.values()

    df_original = pd.DataFrame(
        {'timestamps': Date,
         'value': value
         })

    trend = TimeSeriesAnalysis.simple_moving_average(df_original)  # df['EMA_0.1']
    trend.index = Date

    trend_values = [trend[i] for i in range(0, trend.size)]
    df_trend = pd.DataFrame(
        {'timestamps': Date,
         'value': trend_values
         })
    plot_Trend(Date, trend_values, cluster_name)

def simple_moving_average(df, M = 20):
    df_SMA = df.readability_score.rolling(M, min_periods=3).mean()
    return df_SMA

def plot_Trend(num_docs, feature_frequencies, title):
    # plotting
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(num_docs, feature_frequencies)
    ax.set_ylabel('smoothed feature frequency')
    ax.set_title(title, size=18)
    # ax.legend()
    #plt.savefig('Plots\\' + title + ".png")
    plt.savefig('Graphs\\FEATURES\\' + "V0_"+title + ".png")
    #plt.show()

def normalized_list(feature_frequencies_Sugar):
    max_Sugar = np.amax(np.array(feature_frequencies_Sugar))
    feature_frequencies_Sugar = [float(i / max_Sugar) for i in feature_frequencies_Sugar]
    return feature_frequencies_Sugar




if __name__ == '__main__':

    num_docs = [10,20,30,40,50,60,70,80,90,100]
    feature_frequencies_Sugar = [298,557,968,1262,1298,1526,1618,1692,1782,2000]
    feature_frequencies_Ship = [368,678,1000,1188,1390,1540,1690,1872,1986,2093]
    feature_frequencies_Trade = [635,1033,1235,1414,1591,1750,1895,1994,2093,2234]
    feature_frequencies_Gold = [366,612,770,947,1078,1164,1266,1333,1527,1576]
    feature_frequencies_Gas = [437,591,743,976,1119,1200,1405,1617,1774,1983]

    feature_frequencies_Sugar = normalized_list(feature_frequencies_Sugar)
    feature_frequencies_Ship = normalized_list(feature_frequencies_Ship)
    feature_frequencies_Trade = normalized_list(feature_frequencies_Trade)
    feature_frequencies_Gold = normalized_list(feature_frequencies_Gold)
    feature_frequencies_Gas = normalized_list(feature_frequencies_Gas)




    feature_frequencies_3DPrinting = [2537,3653,4359,4932,5650,6304,6613,7184,7475,7818]
    feature_frequencies_RoboticArms =[1764,2139,2919,3145,3575,3944,4143,4358,4524,4761]
    feature_frequencies_ContanctLenses = [3246,5113,6640,7013,7500,7671,7961,8415,9080,9723]
    feature_frequencies_FoberOpticSensors = [1874,2934,3458,4225,4609,5105,5390,5773,6159,6522]

    feature_frequencies_3DPrinting = normalized_list(feature_frequencies_3DPrinting)
    feature_frequencies_RoboticArms = normalized_list(feature_frequencies_RoboticArms)
    feature_frequencies_ContanctLenses = normalized_list(feature_frequencies_ContanctLenses)
    feature_frequencies_FoberOpticSensors = normalized_list(feature_frequencies_FoberOpticSensors)







    title = 'growth of feature frequency by the size of data collection'
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(num_docs, feature_frequencies_Sugar,label='Sugar')
    ax.plot(num_docs, feature_frequencies_Ship,label='Ship')
    ax.plot(num_docs, feature_frequencies_Trade,label='Trade')
    ax.plot(num_docs, feature_frequencies_Gold,label='Gold')
    ax.plot(num_docs, feature_frequencies_Gas,label='Gas')


    ax.plot(num_docs, feature_frequencies_3DPrinting,'--',label='3D Printing')
    ax.plot(num_docs, feature_frequencies_ContanctLenses,'--',label='Contact Lenses')
    ax.plot(num_docs, feature_frequencies_RoboticArms,'--',label='Robotic Arms')
    ax.plot(num_docs, feature_frequencies_FoberOpticSensors,'--',label='Fiber Optic Sensors')


    ax.set_ylabel('normalized feature frequency')
    ax.set_xlabel('#documents')
    ax.set_title(title, size=18)
    ax.legend(loc='best')
    #plt.savefig('Graphs\\FEATURES\\' + "V0_"+title + ".png")
    plt.show()
