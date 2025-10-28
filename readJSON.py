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


def Json2DF(myfile):

    dataPerTerm = []
    data = json.load(myfile)

    for obj in data:
        # print(obj['fields']['CLMEN'][0])
        temp_dict = {'PN': obj['fields']['PN'][0],
                     'CLMEN': obj['fields']['CLMEN'][0],
                     'TIEN': obj['fields']['TIEN'][0],
                     'AD': obj['fields']['AD'][0]
                     # 'DETD': obj['fields']['DETD'][0],
                     }
        dataPerTerm.append(temp_dict)

    df = pd.DataFrame(dataPerTerm).reset_index()
    return df

def database2allSnippets(df):
    df_snippets = pd.DataFrame()
    df_snippets = df.assign(CLMEN=df.CLMEN.str.split('.')).explode('CLMEN').reset_index(drop=True)
    return df_snippets


def my_snippets_dataframe(theme_terms,df_snippets):
    pattern = '|'.join(theme_terms)
    snippets_df = df_snippets.loc[(df_snippets['CLMEN']).str.lower().str.contains(pattern), ['PN','TIEN','CLMEN','AD']]

    snippets_df['AD'] = pd.to_datetime(snippets_df['AD'])
    snippets_df['AD'] = snippets_df['AD'].dt.date.astype('datetime64')

    return snippets_df



if __name__ == '__main__':

    theme_terms= ["material"]
    fname = 'ContactlensesresultSet.dat'

    with open(fname, encoding="utf8") as myfile:
        df = database2allSnippets(Json2DF(myfile))
        df_snippet = my_snippets_dataframe(theme_terms, df)
        X = df_snippet.CLMEN.tolist()
        index = range(0,len(X))
        df_snippet.reset_index(inplace = True)


    # df_snippet = df_snippet.rename(columns={'index': 'dataset_allsnippets_index'})
    df_snippet = df_snippet.drop('index', axis=1)


    #preparing embedding vectors
    language = "de"
    nlp = rd.loading_langugaemodel(language)
    #Clustering
    labels = Clustering.kmeans_labels(X,nlp)
    group_indx = pd.Series(range(len(labels))).groupby(labels, sort=False).apply(list).tolist()
    print(labels)
    numberOfClusters = len(group_indx)


    #df for each cluster, all in a list
    groupDFlist = []
    for group in group_indx:
        mysortedDF = df_snippet.loc[group, :].sort_values(by="AD")
        groupDFlist.append(mysortedDF)

    #For each cluster a trend is plotted
    for c in range(numberOfClusters):
        cluster_name = "cluster "+str(c)
        # cluster_dates = groupDFlist[c]['AD']
        # print(groupDFlist[c])

        cluster_only_AD_PN_df  = groupDFlist[c][['PN','AD']].drop_duplicates()
        print(cluster_only_AD_PN_df)
        cluster_dates = cluster_only_AD_PN_df['AD']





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


        #plotting
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(Date, trend_values)
        ax.set_ylabel('smoothed frequency')
        ax.set_title(cluster_name, size=18)
        # ax.legend()
        #plt.savefig('myTrends_perTopic\\'+term+ ".png")
        plt.show()

    # for i in range(0,numberOfClusters):
    #     for j in range(0,numberOfClusters):
    #         if i == j:
    #             continue
    #         if i == numberOfClusters-1:
    #             break
    #         set1 = set(groupDFlist[i].PN.tolist())
    #         set2 = set(groupDFlist[j].PN.tolist())
    #         common_set = set1.intersection(set2)
    #         print('{} and {}:\n{}'.format(i,j,common_set))





    # for group in group_indx:
    #     group_df = df_snippet.loc[group,:]
    #     print(group_df)

