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
    #Coocc.plt_g(g, "overall_graph")
    #get_communities(g)

    nodes = list(g.nodes)
    mylist = g.degree(nodes)
    df_node_degreee = pd.DataFrame(mylist, columns=['node', 'node_degree'])
    sliced_df_node_degree = df_node_degreee.loc[df_node_degreee['node_degree'] > degree_limit , :]#& (df_node_degreee['node_degree'] > 11)
    distintive_terms = set(sliced_df_node_degree["node"].tolist())
    ind_feats = get_indexes_features(distintive_terms, features_dict)
    next_nodes = [i[1] for i in ind_feats]
    #indexes = [i[0] for i in ind_feats]

    subGraph_g = g.subgraph(next_nodes)
    #get_longer_clique(subGraph_g)
    print("COMMUNITIES:\n")
    get_communities(subGraph_g)
    Coocc.plt_g(subGraph_g, "next_nodes")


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

def get_max_clique(g):
    cliqueList = list(nx.find_cliques(g))
    max_clq = np.amax([len(clq) for clq in cliqueList])
    for clique in cliqueList:
        if len(clique) == max_clq:
            print(clique)
    print(len(cliqueList))

def get_longer_clique(g):
    cliqueList = list(nx.find_cliques(g))
    max_clq = 3
    for clique in cliqueList:
        if len(clique) >= max_clq:
            print(clique)
    print(len(cliqueList))

def get_communities(g):
    c = SG.girvan_newman(g.copy())
    # find the nodes forming the communities
    node_groups = []
    for i in c:
        node_groups.append(list(i))
    for group in node_groups:
        print(group)
        # print("the max-sized cliques in this comunity:\n")
        # if len(group) > 2:
        #     get_longer_clique(g.subgraph(group))

    print(len(node_groups))

if __name__ == '__main__':
    start = datetime.now()

    fname = 'ContactlensesresultSet.dat'
    topicTerms = ['contact','lens']
    df_whole = dataset.df_PN_AD_DETDCLM(fname)
    docs = df_whole["DETDCLM"].tolist()

    criterion  = "type"
    theme_terms = get_themeTerms(criterion, docs)

    df = dataset.df_PN_AD_DETDCLM_relevantExtracts(theme_terms, fname)
    docs = df["DETDCLM"].tolist()

    # theme_terms.extend(topicTerms)
    # print(theme_terms)
    # docs = remove_searchTerms(docs,theme_terms)


    featurenames_df = Coocc.get_feature_Documentfrequency_df(docs)
    print(featurenames_df)
    featurenames_df.to_csv("results/"+criterion+"_NEW_features_Documentfrequency.csv")




    docs_size = len(docs)
    print(docs_size)



    coocc_featuresdict = Coocc.cooccurence_matrix_docFreq(docs)#Coocc.cooccurence_matrix(docs)
    coocc = coocc_featuresdict[0]
    features_dict = coocc_featuresdict[1]
    print(coocc)
    print(features_dict)
    print(coocc.shape)



    # coocc_tuples_list = []
    # number_of_features = coocc.shape[0]
    # print(number_of_features)
    # for i in range(number_of_features):
    #     for j in range(number_of_features):
    #         num_coooc = coocc[i, j]
    #         coocc_tuples_list.append((features_dict[i], features_dict[j], num_coooc))
    #
    # df_coocc = pd.DataFrame(coocc_tuples_list, columns=['feature_i', 'feature_j', 'num_coooc'])
    # df_sorted = df_coocc.sort_values('num_coooc', ascending=False)
    # k = 100
    # df_top_k = df_sorted[:k]
    # print(df_top_k)

    #
    #graph
    coocc_freq = 35
    g = Coocc.buildingGraph(coocc,features_dict,coocc_freq)
    nodes = list(g.nodes)
    print(len(nodes))
    print(nodes)
    mylist = g.degree(nodes)
    print(mylist)
    df_node_degreee = pd.DataFrame(mylist, columns=['node', 'node_degree'])
    # print(df_node_degreee)
    df_node_degreee = df_node_degreee.sort_values(by=['node_degree'])
    df_node_degreee.to_csv("results/"+criterion+"_new_df_node_degreee.csv")
    sliced_df_node_degreee = df_node_degreee.loc[df_node_degreee['node_degree'] < 40, :]
    #Coocc.plt_g(g, criterion)


    next_nodes = list((set(features_dict) - set(nodes)).union(set(sliced_df_node_degreee["node"].tolist())))
    print(next_nodes)
    coocc_freq = 20
    ind_feats = get_indexes_features(next_nodes,features_dict)
    print(ind_feats)
    next_nodes = [i[1] for i in ind_feats]
    indexes = [i[0] for i in ind_feats]
    mat = coocc[indexes]
    mat = mat[:, indexes]
    print(mat)
    print(mat.shape)
    print(type(mat))

    g = Coocc.buildingGraph(mat, next_nodes, coocc_freq)
    nodes = list(g.nodes)
    # print(len(nodes))
    # print(nodes)
    mylist = g.degree(nodes)
    #print(mylist)
    df_node_degreee = pd.DataFrame(mylist, columns=['node', 'node_degree'])
    #print(df_node_degreee)
    df_node_degreee = df_node_degreee.sort_values(by=['node_degree'])
    df_node_degreee.to_csv("results/"+criterion+"_new_df_node_degreee_next_V1.csv")
    #
    # sliced_df_node_degreee = df_node_degreee.loc[df_node_degreee['node_degree'] > 30, :]
    # subnodes = sliced_df_node_degreee["node"].tolist()
    # g = g.subgraph(subnodes)
    # #g = Coocc.buildingGraph(mat, next_nodes, coocc_freq)


    single_nodes = list((set(next_nodes) - set(nodes)))
    print("final single_nodes:\n {}".format(single_nodes))



    c = SG.girvan_newman(g.copy())
    # find the nodes forming the communities
    node_groups = []
    for i in c:
        node_groups.append(list(i))
    for group in node_groups:
        print(group)
        # print("the max-sized cliques in this comunity:\n")
        # if len(group) > 2:
        #     get_longer_clique(g.subgraph(group))

    print(len(node_groups))

    # print("THE CLIQUES:\n\n\n")
    # get_max_clique(g)

    #
    Coocc.plt_g(g,criterion)

    end = datetime.now()
    print("elapsed time %s" % (end - start))































