#-*- coding: utf-8 -*-
#installation: python -m spacy download zh_core_web_lg
import os
import re
import sys
from datetime import datetime
from os import path
import codecs
import pandas as pd
import numpy as np
import readData as rd
import Clustering
from datetime import datetime
import re
from collections import Counter
import matplotlib.pyplot as plt
import math
import scipy.stats as stats
from statsmodels.tsa.seasonal import seasonal_decompose
from datetime import date

timestamps = [1,2,3,4,5,6,7,8,9,10,11,12,13,14]
#Y_values = [1,2,4,3,5,4,6,7,6,8,6,8,9,10]
Y_values = [10,4,9,3,5,2,4,5,1,1,10,5,1,10]


def trend_detection(timestamps,Y_values):
    message = ''
    tau, p_value = stats.kendalltau(timestamps, Y_values)
    print(tau)
    if math.fabs(tau) < 0.52:#p_value > 0.05 or
        #print('with p-value: {} and tau: {} results are inaccurate'.format(p_value,tau))
        message = 'inaccurate'
    else:
        if tau > 0.51:
            message = 'uptrend'
        if tau < -0.51:
            message = 'downtrend'
    return message

#smoothed time series/trend
#df should have a column named values representing Y values over time, it can be number of terms, default M = 10
def simple_moving_average(df, M = 20):
    df_SMA = df.value.rolling(M, min_periods=1).mean()
    return df_SMA

#not good for trend detection as takes into account all the observations
def cumulative_moving_average(df):
    df_CMA = df.value.expanding().mean()
    return df_CMA

#used to ignore noise in data, sensitive to recent changes and weights more the recent data
#smaller alpha makes it more smooth but less accurate
def exponential_moving_average(df):
    df_EMA = df.value.ewm(alpha=0.1, adjust=False).mean()
    return df_EMA

def calculate_seasonal_trend(Date, value):
    data_tuples = list(zip(Date, value))
    newdf = pd.DataFrame(data_tuples, columns=['Date', 'Value'])
    # seasonal trends
    # newdf['Date'] = df_term_dates['period_end']
    newdf.set_index('Date', inplace=True)
    analysis = newdf[['Value']].copy()
    decompose_result_mult = seasonal_decompose(analysis, model="additive", period=4)  # extrapolate_trend='freq',
    #trend = decompose_result_mult.trend
    seasonal = decompose_result_mult.seasonal
    return seasonal

def calculate_smoothed_trend(Date, value):
    df = pd.DataFrame(
        {'timestamps': Date,
         'value': value
         })
    data_tuples = list(zip(Date, value))
    newdf = pd.DataFrame(data_tuples, columns=['Date', 'Value'])
    # seasonal trends
    # newdf['Date'] = df_term_dates['period_end']
    newdf.set_index('Date', inplace=True)
    analysis = newdf[['Value']].copy()
    decompose_result_mult = seasonal_decompose(analysis, model="additive", period=4)  # extrapolate_trend='freq',
    trend = decompose_result_mult.trend
    #seasonal = decompose_result_mult.seasonal
    return trend

def trend_in_recent_n_years(df_trend):
    start_date = df_trend['timestamps'].tolist()[-1] - pd.DateOffset(years=5)  # pd.to_datetime("2006-01-01")
    df_slidingwindow = df_trend.loc[
        (df_trend['timestamps'] >= start_date), ['timestamps', 'value']]  # [int(trendSize / 2):trendSize - 1]
    half_dates = df_slidingwindow['timestamps']
    half_trend_values = df_slidingwindow['value']
    half_trendname = trend_detection(half_dates, half_trend_values)

    return half_trendname

def uptrends_within(df_trend):
    n = 3
    k= 4
    df_trendSituation = pd.DataFrame(columns=['start_date', 'end_date', 'situation'])
    j = 0
    trendSize = len(df_trend.index)
    for i in range(0, trendSize - n, n):
        df_slidingwindow = df_trend[i:i + k]
        dates = df_slidingwindow['timestamps']
        trend_values = df_slidingwindow['value']
        trendname = trend_detection(dates, trend_values)
        df_trendSituation.loc[j, 'start_date'] = df_slidingwindow['timestamps'].iloc[0]
        df_trendSituation.loc[j, 'end_date'] = df_slidingwindow['timestamps'].iloc[-1]
        df_trendSituation.loc[j, 'situation'] = trendname
        j = j + 1
    df_slidingwindow = df_trend[i:trendSize-1]
    dates = df_slidingwindow['timestamps']
    trend_values = df_slidingwindow['value']
    trendname = trend_detection(dates, trend_values)
    df_trendSituation.loc[j, 'start_date'] = df_slidingwindow['timestamps'].iloc[0]
    df_trendSituation.loc[j, 'end_date'] = df_slidingwindow['timestamps'].iloc[-1]
    df_trendSituation.loc[j, 'situation'] = trendname




    # uptrend detection
    df_trendSituation['situation_upshifted'] = df_trendSituation['situation'].shift(-1)
    # df_trendSituation['df_uptrend_flag'] = ((df_trendSituation['situation'] == 'inaccurate') & (
    #             df_trendSituation['situation_upshifted'] == 'uptrend')) | (
    #                                                    df_trendSituation['situation'] == 'uptrend')
    df_trendSituation['df_uptrend_flag'] = ((df_trendSituation['situation'] == 'inaccurate') & (
            df_trendSituation['situation_upshifted'] == 'uptrend')) | (
                                                   df_trendSituation['situation'] == 'uptrend') | (
                                                       (df_trendSituation['situation'] == 'uptrend') &
                                               (df_trendSituation['situation_upshifted'] == 'inaccurate'))

    pd.options.display.max_colwidth = 300
    #print(df_trendSituation)
    # df_uptrend = df_trendSituation.loc[(df_trendSituation['situation']=='uptrend'), ['start_date', 'end_date']]
    #print('uptrends table')
    True_index_list = df_trendSituation.index[df_trendSituation['df_uptrend_flag'] == True].tolist()
    #print(True_index_list)
    group = []
    final_uptrend_list = []
    for i in range(0, len(True_index_list) - 1):
        if True_index_list[i + 1] - True_index_list[i] == 1:
            if len(group) == 0:
                group.append(True_index_list[i])
                group.append(True_index_list[i + 1])
                if len(True_index_list) - 1 == i + 1:
                    final_uptrend_list.append(group)

            else:
                group.append(True_index_list[i + 1])

                if len(True_index_list) - 1 == i + 1:
                    final_uptrend_list.append(group)

        else:
            if len(group) > 0:
                final_uptrend_list.append(group)
                group = []



    #print(final_uptrend_list)
    # subset_df_trendSituation = pd.DataFrame(columns=['start_date', 'end_date'])
    uptrend_interval = []
    uptrend_interval_list = []
    for grp in final_uptrend_list:
        if len(grp) > 1:
            #print(grp)
            # subset_df_trendSituation = df_trendSituation.loc[[grp[0], grp[-1]], ['start_date', 'end_date']]
            uptrend_begin = df_trendSituation.iloc[grp[0]]['start_date']
            uptrend_end = df_trendSituation.iloc[grp[-1]]['end_date']
            uptrend_interval = [uptrend_begin, uptrend_end]
            uptrend_interval_list.append(uptrend_interval)
    #print(uptrend_interval_list)
    return uptrend_interval_list

def isin_time_interval(givenDate,date1,date2):
    givenDate = date.fromisoformat(givenDate)
    start=date.fromisoformat(date1)
    end=date.fromisoformat(date2)
    return start <= givenDate <= end

'''
print(trend_detection(timestamps,Y_values))
df = pd.DataFrame(
    {'timestamps': timestamps,
     'value': Y_values
    })


###seasonal trend###
df['Date'] = pd.date_range('2015-07-01', '2015-07-14')#pd.to_datetime(df['timestamps'])
df.set_index('Date', inplace=True)

analysis = df[['value']].copy()


decompose_result_mult = seasonal_decompose(analysis, model="multiplicative")

trend = decompose_result_mult.trend
seasonal = decompose_result_mult.seasonal
residual = decompose_result_mult.resid

print(trend)
print('\n')
print(seasonal)
print('\n')
print(residual)
#
# plt = decompose_result_mult.plot()
# plt.show()




#plotting

df['EMA_0.1'] = simple_moving_average(df)
# colors for the line plot
colors = ['green']

#df[['average_temperature', 'EMA']] to print more trends in one plot you can add columns to the df; all goes to the y values
#accordingly colors and labels should be set to match the number of df columns df[['EMA_0.1']].
seasonal.plot(color=colors, linewidth=3, figsize=(12,6), alpha=0.8)

# modify ticks size
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.legend(labels=['Y_values'], fontsize=14)

# title and labels
plt.title('an example of exponential moving average', fontsize=20)
plt.xlabel('Year', fontsize=16)
plt.ylabel('Y-values', fontsize=16)
plt.show()

'''



