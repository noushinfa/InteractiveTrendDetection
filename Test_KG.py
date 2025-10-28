import os
import sys
import sys, json
import numpy as np
import pandas as pd
import readData as rd
from collections import Counter
import TimeSeriesAnalysis
import matplotlib.pyplot as plt
import Plotting
import ast
import cooccurrence as Coocc
import createDataset as dataset
import Text_Preprocessing as tp
import  FeatureSelection as fs
import createDataset as dataset
import GoldStandard as GS
import SemanticGraph as SG
from datetime import datetime
import networkx as nx
import math





def plot_Trend(Date, trend_values, title):
    # plotting
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(Date, trend_values)
    ax.set_ylabel('smoothed frequency')
    ax.set_title(title, size=18)
    # ax.legend()
    plt.savefig('TRENDS\\DE_new\\' + title + ".png")
    # plt.show()


def plot_Trend_from_df_dates(cluster_dates, cluster_name):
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


def df_dates_Counter(cluster_dates):
    dates4term_list = [i for i in cluster_dates]
    counter_date_freq = Counter(dates4term_list)
    Date = counter_date_freq.keys()
    value = counter_date_freq.values()

    df_original = pd.DataFrame(
        {'timestamps': Date,
         'value': value
         })
    return df_original


def df_for_smoothedTrend(df_original):
    Date = df_original["timestamps"]
    trend = TimeSeriesAnalysis.simple_moving_average(df_original)  # df['EMA_0.1']
    trend.index = Date
    trend_values = [trend[i] for i in range(0, trend.size)]
    df_trend = pd.DataFrame(
        {'timestamps': Date,
         'value': trend_values
         })
    return df_trend


def get_themeTerms(theme,docs):
    #theme = 'material'
    print(theme)
    tokens_set = set()
    for doc in docs:
        doc_tokens = set(tp.tokenize4Embedding(doc))
        tokens_set.update(doc_tokens)
    print(len(tokens_set))
    theme_terms = GS.get_theme_terms(theme, tokens_set)
    print(len(theme_terms))
    print(theme_terms)

    return theme_terms

def remove_searchTerms(docs,theme_terms):
    updated_docs = []
    for doc in docs:
        for t in theme_terms:
            doc = doc.replace(t, "")
        updated_docs.append(doc)
    docs = updated_docs
    return docs


def get_indexes_features(myFeatures,features_dict):
    myFeaturres_index = [(i,v) for i, v in enumerate(features_dict) if v in myFeatures]
    return myFeaturres_index


def get_distintive_terms(coocc, features_dict, coocc_freq,degree_limit):

    g = Coocc.buildingGraph(coocc, features_dict, coocc_freq)
    nodes = list(g.nodes)
    mylist = g.degree(nodes)
    df_node_degreee = pd.DataFrame(mylist, columns=['node', 'node_degree'])
    sliced_df_node_degree = df_node_degreee.loc[df_node_degreee['node_degree'] < degree_limit, :]
    distintive_terms = set(sliced_df_node_degree["node"].tolist())
    ind_feats = get_indexes_features(distintive_terms, features_dict)
    next_nodes = [i[1] for i in ind_feats]
    #indexes = [i[0] for i in ind_feats]
    return next_nodes

def get_distintive_terms_nodeDegree(coocc, features_dict, coocc_freq,degree_limit):

    g = Coocc.buildingGraph(coocc, features_dict, coocc_freq)
    nodes = list(g.nodes)
    mylist = g.degree(nodes)
    df_node_degreee = pd.DataFrame(mylist, columns=['node', 'node_degree'])
    df = df_node_degreee.loc[df_node_degreee['node_degree'] < degree_limit, :]
    max_degree = df["node_degree"].max()

    df['node_weight'] = df['node_degree'].apply(lambda x: round(math.log(float(max_degree/x),10), 2))


    ziplist = list(zip(df.node, df.node_weight))

    return ziplist






if __name__ == '__main__':
    start = datetime.now()

    fname = 'All_FOUR_patents.dat'
    topicTerms = ['contact','lens']
    df_whole = dataset.df_PN_AD_DETDCLM(fname)
    docs = df_whole["DETDCLM"].tolist()

    criterion  = "four domains"
    # theme_terms = get_themeTerms(criterion, docs)
    #
    # df = dataset.df_PN_AD_DETDCLM_relevantExtracts(theme_terms, fname)
    # docs = df["DETDCLM"].tolist()

    # theme_terms.extend(topicTerms)
    # print(theme_terms)
    # docs = remove_searchTerms(docs,theme_terms)

    featurenames_df = Coocc.get_feature_Documentfrequency_df(docs)
    print(featurenames_df)
    featurenames_df.to_csv("results/"+criterion+"_features_Documentfrequency.csv")

    docs_size = len(docs)
    print(docs_size)

    coocc_featuresdict = Coocc.cooccurence_matrix_docFreq(docs)#Coocc.cooccurence_matrix(docs)
    coocc = coocc_featuresdict[0]
    features_dict = coocc_featuresdict[1]
    print(coocc)
    print(features_dict)
    print(coocc.shape)

    #graph
    coocc_freq = 120
    coocc_freq_lst = [500]#[20,30,40]#[100,80,60,40,30,20]
    for coocc_freq in coocc_freq_lst:
        print(coocc_freq)
        g = Coocc.buildingGraph(coocc,features_dict,coocc_freq)
        nodes = list(g.nodes)

        print(len(nodes))
        print(nodes)

        mylist = g.degree(nodes)
        print(mylist)
        df_node_degreee = pd.DataFrame(mylist, columns=['node', 'node_degree'])
        # print(df_node_degreee)
        df_node_degreee = df_node_degreee.sort_values(by=['node_degree'])
        df_node_degreee.to_csv("results/degree_files/" + criterion + "_df_node_degreee.csv")
        # sliced_df_node_degreee = df_node_degreee.loc[df_node_degreee['node_degree'] < 40, :]
        #
        #
        title = criterion+"_"+str(coocc_freq)
        Coocc.plt_g(g,title)






    end = datetime.now()
    print("elapsed time %s" % (end - start))































