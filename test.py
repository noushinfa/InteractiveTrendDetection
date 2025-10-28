import re

import numpy as np

from FeatureSelection import features_UDFS,features_NDFS, features_MCFS,features_LS,filtered_vectors,features_SPEC,features_low_variance
import Text_Preprocessing as tp
import  FeatureSelection as fs
import createDataset as dataset
import FCM_clustering as fcmclustering
import Embeddings_Vectors as EMVEC
import pandas as pd
import ast


# a = np.arange(12).reshape(3, 4)
# print(a)
# mylist = [0, 2]
# mylist = np.array(mylist)
# a_del = np.delete(a, mylist, axis=1)
# print(a_del)

def filtered_X_and_features(method, data_tuples):
    # get top IR ranked documents features
    #method = 'LP'
    #data_tuples = list(zip(topic_dict.keys(), topic_dict.values()))
    X_and_features = tp.data_to_np_TFIDF_Vector_features_tuples(data_tuples)
    X = X_and_features[0]
    features_dict = X_and_features[1]
    filteredFeatures = fs.get_selected_stem_features(method, X, features_dict)
    print("number pf features:")
    print(len(filteredFeatures))
    #filteredFeatures = ['acrylamid', 'acyl', 'alkylsulfonyl', 'amidoethyl', 'aralkyl', 'dihydroxypropyl', 'hydrationtreatmentliquiddiamet', 'hydrolyz', 'hydroxymethylacrylamid', 'perfluoroalkylsulfonyl', 'zirconium', 'circumferenti']
    X_and_features_filtered = tp.get_TFIDF_Vector_features_vocabGiven(data_tuples, filteredFeatures)


    return X_and_features_filtered

def number_of_features(fname, n):
    datadictdf = dataset.PN_fulltext_dict(fname, n)
    data_tuples = list(zip(datadictdf['PN'], datadictdf['fulltext']))

    dataset_list = [i[1] for i in data_tuples]
    ft = " . ".join(dataset_list)
    print("#terms in dataset: {}".format(len(ft.split(" "))))

    X_and_features = tp.data_to_np_TFIDF_Vector_features_tuples(data_tuples)
    #X = X_and_features[0]
    features_dict = X_and_features[1]


    return len(features_dict.keys())



def get_potential_clusters(soft_predict_lst):
    clusters = []
    max_2_decimals = round(np.amax(soft_predict_lst),2)
    for i in range(0,len(soft_predict_lst)):
        if round(soft_predict_lst[i],2) == max_2_decimals:
            clusters.append(i)
    #print(clusters)
    return clusters


def get_overlapping_clusters_df(PNs,X_labels_soft):

    datalst = []
    for i in range(0,len(PNs)):
        dict4df = {
            "PN": PNs[i],
            "Cluster_IDs": get_potential_clusters(X_labels_soft[i])
        }
        datalst.append(dict4df)
    df = pd.DataFrame(datalst).reset_index()
    #print(df)
    return df

def get_overlapping_clusters(k,df):
    clusters = []
    #df["Cluster_IDs"] = [ast.literal_eval(lst) for lst in df["Cluster_IDs"]]
    df = df.explode('Cluster_IDs', ignore_index=True).drop_duplicates(
        subset=["PN", "Cluster_IDs"], keep="first").drop_duplicates()
    for i in range(0,k):
        df_cluster = df.loc[df['Cluster_IDs'] == i, :]
        clusters.append(df_cluster["PN"].tolist())
    return clusters







#
# fnames = ['FiberOpticSensorsResultSet7Nov2016.dat']#['RoboticArmsResultSet.dat','3DPrintingresultset.dat','ContactlensesresultSet.dat']
# for fname in fnames:
#     print(fname)
#     print("number_of_features:")
#     numbers = range(10,110,10)
#     for n in numbers:
#         print(number_of_features(fname, n))







theme_terms= ["material","composed"]#["help","benefit"," usage "," use ","application"]
fname = 'ContactlensesresultSet.dat'
#
#datadict = dataset.PN_relevantExtracts_Claim_dict(theme_terms,fname)
#datadict = dataset.PN_relevantExtracts_ClaimandDETD_dict(theme_terms,fname)
#datadict = dataset.PN_ClaimandDETD_dict(fname)
datadict = dataset.PN_Claim_dict(fname)
data_tuples = list(zip(datadict.keys(), datadict.values()))



#
# X_and_features = tp.data_to_np_TFIDF_Vector_features_tuples(data_tuples)
# X = X_and_features[0]

methods = ["LP","SPEC","NDFS","UDFS"]
for method in methods:
    print(method)
    #print(filtered_X_and_features(method, datadict)[1])
    #TFIDF
    X = filtered_X_and_features(method, data_tuples)[0]

    #Doc2Vec
    #X = EMVEC.Gensim_Doc2Vec(datadict.values())


    print(type(X))
    print(X.shape)
    k = 5
    fcm = fcmclustering.FCM_X(X, k)
    X_labels = fcmclustering.FCM_cluster_labels(fcm, X)
    #soft labels
    X_labels_soft = fcmclustering.FCM_cluster_softlabels(fcm,X)
    print(X_labels_soft)
    #print PNs in clusters
    PNs = list(datadict.keys())
    df = get_overlapping_clusters_df(PNs,X_labels_soft)
    fcm_clustersByPNs = get_overlapping_clusters(k, df)
    print(fcm_clustersByPNs)

    stdDeviationLst = []
    for i in range(0,260):
        #print(X_labels[i])
        #print("deviation:")
        stdDeviationLst.append(np.std(X_labels_soft[i]))
    print(np.average(stdDeviationLst))
    # labels = np.unique(X_labels)
    # for label in labels:
    #     cluster_indexes = [i for i, l in enumerate(X_labels) if l == label]
    #     cluster_Doc_IDs = [tuple[0] for i, tuple in enumerate(data_tuples) if i in cluster_indexes]
    #     print(label)
    #     print(cluster_Doc_IDs)
    #     print("\n\n\n")






#
# X_and_features = tp.data_to_np_TFIDF_Vector_features(datadict)
# X = X_and_features[0]
# features_dict = X_and_features[1]
#
# print(features_dict)
# print(len(features_dict.values()))
# print(X.shape)
# # print(X[1,9])
# #
# #
# # print(np.nonzero(X[:2]))
# X_ls_filtered = filtered_vectors(X,features_dict,"LP")
# print(X_ls_filtered.shape)
# X_ls_filtered = filtered_vectors(X,features_dict,"SPEC")
# print(X_ls_filtered.shape)
# #
#
# X_ranked_features_idx_ls = features_LS(X)
# print(X_ranked_features_idx_ls)
#
# X_ranked_features_idx_spec = features_SPEC(X)
# print(X_ranked_features_idx_spec)
#
# X_low_variance = features_low_variance(X, t=0.00001 )
# print(X_low_variance.shape)
#
#
# X_ranked_features_idx_ndfs = features_NDFS(X)
# print(X_ranked_features_idx_ndfs)
# X_ndfs_filtered = filtered_vectors(X,features_dict,"NDFS")
# print(X_ndfs_filtered.shape)
#
#
# X_ranked_features_idx_udfs = features_UDFS(X)
# print(X_ranked_features_idx_udfs)
# X_rfs_filtered = filtered_vectors(X,features_dict,"UDFS")
# print(X_rfs_filtered.shape)


# print(X_low_variance[1,9])

