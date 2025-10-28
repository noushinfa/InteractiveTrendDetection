# -*- coding: utf-8 -*-
import os
import sys
import codecs
import pandas as pd
from datetime import datetime
import numpy as np
import json
import codecs
import re
import FCM_clustering as FCM
import  networkx as nx
import cdlib
from cdlib import evaluation, algorithms
import re
from FeatureSelection import features_UDFS,features_NDFS, features_MCFS,features_LS,filtered_vectors,features_SPEC,features_low_variance
import Text_Preprocessing as tp
import  FeatureSelection as fs
import createDataset as dataset
import FCM_clustering as fcmclustering
import Embeddings_Vectors as EMVEC
import pandas as pd
import ast
from sklearn.preprocessing import MaxAbsScaler,minmax_scale,MinMaxScaler,StandardScaler
from KG_embeddings import readData as rd_graph
from KG_embeddings.SemanticGraph import similarity_func
from datetime import datetime
import cooccurrence as Coocc
import  cooccKGEvolution as KG
from sklearn.decomposition import TruncatedSVD






def get_theme_terms(u, vlist,simlim):
    theme_terms_lst = []
    theme_terms_lst.append(u)
    language = "en"
    nlp = rd_graph.loading_langugaemodel(language)

    for v in vlist:
        sim = similarity_func(u, v, nlp)
        if sim > simlim:
            theme_terms_lst.append(v)
    return theme_terms_lst

def get_GS_dictionary(gs_file_perTopic, criterion):
    file_lines_list = gs_file_perTopic.readlines()
    gs_dictionary = {}

    for i, line in enumerate(file_lines_list):
        if "-" + criterion + "-" in line:
            cluster_name = line.strip().split(" ")[1]
            cluster_PNlist = file_lines_list[i + 1].strip().replace("[", "").replace("]", "").split(", ")
            gs_dictionary.update({cluster_name: cluster_PNlist})

    gs_file_perTopic.close()
    return gs_dictionary


def fcm_soft_labels(k,X):
    k = 5
    fcm = FCM.FCM_X(X, k)
    #X_labels = FCM_cluster_labels(fcm, X)
    X_softlabels = FCM.FCM_cluster_softlabels(fcm,X)
    return  X_softlabels

#FCM

def get_potential_clusters(soft_predict_lst):
    clusters = []
    max_2_decimals = round(np.amax(soft_predict_lst),2)
    for i in range(0,len(soft_predict_lst)):
        if round(soft_predict_lst[i],2) == max_2_decimals:
            clusters.append(i)
    #print(clusters)
    return clusters



def filtered_X_and_features(method, data_tuples):

    X_and_features = tp.data_to_np_TFIDF_Vector_features_tuples(data_tuples)
    X = X_and_features[0]
    features_dict = X_and_features[1]
    filteredFeatures = fs.get_selected_stem_features(method, X, features_dict)
    X_and_features_filtered = tp.get_TFIDF_Vector_features_vocabGiven(data_tuples, filteredFeatures)

    return X_and_features_filtered


def Overlapping_NMI(comm1,comm2):
    """
        Overlapping Normalized Mutual Information between two clusterings.

        Extension of the Normalized Mutual Information (NMI) score to cope with overlapping partitions.
        This is the version proposed by McDaid et al. using a different normalization than the original LFR one. See ref.
        for more details.

        :param first_partition: NodeClustering object
        :param second_partition: NodeClustering object
        :param normalization: one of "max" or "LFK". Default "max" (corresponds to the main method described in the article)
        :return: MatchingResult object

        :Example:

        # >>> from cdlib import evaluation, algorithms
        # >>> g = nx.karate_club_graph()
        # >>> louvain_communities = algorithms.louvain(g)
        # >>> leiden_communities = algorithms.leiden(g)
        # >>> evaluation.overlapping_normalized_mutual_information_MGH(louvain_communities,leiden_communities)
        :Reference:

        1. McDaid, A. F., Greene, D., & Hurley, N. (2011). Normalized mutual information to evaluate overlapping community finding algorithms. arXiv preprint arXiv:1110.2515. Chicago
        """

    #eval = evaluation.overlapping_normalized_mutual_information_MGH(comm2,comm1)
    eval = evaluation.overlapping_normalized_mutual_information_LFK(comm2,comm1)

    return eval

def overlapping_F1_measure(comm1,comm2):
    """
        Compute the average F1 score of the optimal algorithms matches among the partitions in input.
        Works on overlapping/non-overlapping complete/partial coverage partitions.

        :param first_partition: NodeClustering object
        :param second_partition: NodeClustering object
        :return: MatchingResult object


        :Reference:

        1. Rossetti, G., Pappalardo, L., & Rinzivillo, S. (2016). `A novel approach to evaluate algorithms detection internal on ground truth. <https://www.researchgate.net/publication/287204505_A_novel_approach_to_evaluate_community_detection_algorithms_on_ground_truth/>`_ In Complex Networks VII (pp. 133-144). Springer, Cham.
        """

    eval = evaluation.f1(comm2, comm1)
    return eval

def omega_clusters(comm1,comm2):
    eval = evaluation.omega(comm1,comm2)
    return eval

def nf1_clusters(comm1,comm2):
    eval = evaluation.nf1(comm2,comm1)

    return eval


def intersection(lst1, lst2):
    return list(set(lst1) & set(lst2))
def purity_onAverage(comm1, comm2):
    to_aver_lst = []
    for cluster in comm2:
        #print('cluster : {}'.format(cluster))
        max_overlap = 0
        cluster_size = len(cluster)
        for gold_cluster in comm1:
            overlap_size = len(intersection(gold_cluster, cluster))
            if overlap_size > max_overlap:
                max_overlap = overlap_size
                gscluster = gold_cluster
        #print('matches cluster : {} with {}'.format(gscluster,float(max_overlap / cluster_size)))
        if cluster_size != 0:
            to_aver_lst.append(float(max_overlap / cluster_size))
        else: continue
    #print(to_aver_lst)
    return np.average(np.array(to_aver_lst))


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



def fcm_clusters(k,X):

    fcm = fcmclustering.FCM_X(X, k)
    X_labels = fcmclustering.FCM_cluster_labels(fcm, X)
    # soft labels
    X_labels_soft = fcmclustering.FCM_cluster_softlabels(fcm, X)
    print(X_labels_soft)
    # print PNs in clusters
    PNs = list(datadict.keys())
    df = get_overlapping_clusters_df(PNs, X_labels_soft)
    fcm_clustersByPNs = get_overlapping_clusters(k, df)
    #print(fcm_clustersByPNs)
    return fcm_clustersByPNs


def groundTruth_clusters(c):
    # Gold Standard
    if c == "use":
        criterion = 'U'
    elif c == "material":
        criterion = 'M'
    elif c == "type":
        criterion = 'T'
    elif c == "technology":
        criterion = 'T'
    elif c == "application":
        criterion = 'A'
    elif c == "part":
        criterion = 'P'

    name_of_cluster = ''
    gs_file_perTopic = codecs.open("epfullClasses/3DPrinting" + '.txt', 'r', 'utf-8-sig')
    GS_dictionary_perCriterion = get_GS_dictionary(gs_file_perTopic, criterion)
    GS_classes_perCriterion = list(GS_dictionary_perCriterion.values())
    # print(GS_classes_perCriterion)
    comm1 = GS_classes_perCriterion

    return comm1

if __name__ == '__main__':
    start = datetime.now()


    fname = '3DPrintingresultset.dat'
    datadict = dataset.PN_ClaimandDETD_dict(fname)#.PN_Claim_dict(fname)
    data_tuples = list(zip(datadict.keys(), datadict.values()))
    docs = list(datadict.values())


    #print("NO CRITERION GIVEN")
    criterion_Flag = True
    theme_capitals = ['Technology','Material','Application']
    str_Vec = ''
    for theme_capital in theme_capitals:

        simlim = 0.50
        criterion_string = '\midrule' + '\n' + '\multirow{24}{*}{' + theme_capital + '}\n'

        # if theme_capital == 'Type':
        #     simlim =
        # elif theme_capital == 'Material':
        #     simlim =
        # elif theme_capital == 'Use':
        #     simlim =


        if criterion_Flag:
            #with theme_terms
            theme = theme_capital.lower()
            comm1 = groundTruth_clusters(theme)
            print(theme)
            tokens_set = set()
            for doc in docs:
                doc_tokens = set(tp.tokenize4Embedding(doc))
                tokens_set.update(doc_tokens)
            print(len(tokens_set))
            theme_terms = get_theme_terms(theme, tokens_set,simlim)
            print(len(theme_terms))
            print(theme_terms)
            datadict = dataset.PN_relevantExtracts_ClaimandDETD_dict(theme_terms,fname)#.PN_relevantExtracts_Claim_dict(theme_terms,fname)
            data_tuples = list(zip(datadict.keys(), datadict.values()))
            docs = list(datadict.values())
            keys = list(datadict.keys())

            sum = 0
            for doc in docs:
                sum = sum+len(doc.split(" "))
            print('#docs: {} \n theme: {} '.format(sum,theme))

            updated_docs = []
            for doc in docs:
                for t in theme_terms:
                    doc = doc.replace(t, "")
                updated_docs.append(doc)
            docs = updated_docs

        # TFIDF
        method = "SPEC"
        X1 = filtered_X_and_features(method, data_tuples)[0]
        svd = TruncatedSVD(n_components=5, n_iter=7, random_state=42)
        X1 = svd.fit_transform(X1)

        scaler = MaxAbsScaler().fit(X1)  # MinMaxScaler().fit(X)
        X1 = scaler.transform(X1)




        # Doc2Vec
        X2 = EMVEC.Gensim_Doc2Vec(docs)


        #AutoEncoder
        num_words = 2000#2000  # total numebr of words
        maxlen = 100#100  # maximum length of a document
        embed_dim = 128  # 128
        batch_size = 14  # 512

        docs_internally_tokenized = [" ".join(tp.tokenize4Embedding(doc)) for doc in docs]#docs
        sentences = docs_internally_tokenized
        vecs_Autoencoder = EMVEC.Autoencoder_2_Vec(sentences, num_words, maxlen, embed_dim, batch_size)
        X3 = vecs_Autoencoder


        #FCM
        #k = 24
        K_lst = [5,10,15,20,25,30]
        k_cluster_string = ''
        for k in K_lst:
            cluster_str = '&\multirow{3}{*}{'+ str(k) + '}\n'

            print('number of clusters: {}'.format(k))
            # print("X_Graph:\n")
            # comm2_Graph = fcm_clusters(k, X_Graph)
            print("X_TFIDF:\n")
            comm2_1 = fcm_clusters(k,X1)
            clusersizelist = [len(c) for c in comm2_1 if len(c) != 0]
            if np.sum(clusersizelist) == 0:
                continue

            #print(comm2_1)
            print("X_Doc2Vec:\n")
            comm2_2 = fcm_clusters(k, X2)
            clusersizelist = [len(c) for c in comm2_2 if len(c) != 0]
            if np.sum(clusersizelist) == 0:
                continue

            #print(comm2_2)
            print("X_Autoencoder:\n")
            comm2_3 = fcm_clusters(k, X3)
            clusersizelist = [len(c) for c in comm2_3 if len(c) != 0]
            if np.sum(clusersizelist) == 0:
                continue

            #print(comm2_3)

            #print(comm2_1)
            # print(comm2_2)
            # print(comm2_3)


            # print("TFIDF_GRAPH:")
            # print('NMI: {}'.format(Overlapping_NMI(comm1, comm2_Graph)))
            # print('F1: {}'.format(overlapping_F1_measure(comm1, comm2_Graph)))
            # print('nf1: {}'.format(nf1_clusters(comm1, comm2_1)))
            # print('Averaged Purity: {}'.format(purity_onAverage(comm1, comm2_Graph)))

            # print("TFIDF:")
            # print('NMI: {}'.format(Overlapping_NMI(comm1,comm2_1)))
            # print('F1: {}'.format(overlapping_F1_measure(comm1,comm2_1)))
            # print('nf1: {}'.format(nf1_clusters(comm1, comm2_1)))
            # print('Averaged Purity: {}'.format(purity_onAverage(comm1, comm2_1)))
            #
            #
            # print("Doc2Vec:")
            # print('NMI: {}'.format(Overlapping_NMI(comm1, comm2_2)))
            # print('F1: {}'.format(overlapping_F1_measure(comm1, comm2_2)))
            # print('nf1: {}'.format(nf1_clusters(comm1, comm2_2)))
            # print('Averaged Purity: {}'.format(purity_onAverage(comm1, comm2_2)))
            #
            # print("Autoencoder:")
            # print('NMI: {}'.format(Overlapping_NMI(comm1, comm2_3)))
            # print('F1: {}'.format(overlapping_F1_measure(comm1, comm2_3)))
            # print('nf1: {}'.format(nf1_clusters(comm1, comm2_3)))
            # print('Averaged Purity: {}'.format(purity_onAverage(comm1, comm2_3)))

            #TFIDF
            float_NMI_TFIDF = float(str(Overlapping_NMI(comm1, comm2_1)).split("=")[1].split(",")[0])
            float_F1_TFIDF = float(str(overlapping_F1_measure(comm1, comm2_1)).split("=")[1].split(",")[0])
            # float_nf1 = float(str(nf1_clusters(comm1, comm2_2)).split("=")[1].split(",")[0])
            float_pur_TFIDF = purity_onAverage(comm1, comm2_1)
            NMI_TFIDF = round(float_NMI_TFIDF, 2)
            F1_TFIDF = round(float_F1_TFIDF, 2)
            # nf1 = round(float_nf1,2)
            pur_TFIDF = round(float_pur_TFIDF, 2)

            #Doc2Vec
            float_NMI_Doc2Vec = float(str(Overlapping_NMI(comm1, comm2_2)).split("=")[1].split(",")[0])
            float_F1_Doc2Vec = float(str(overlapping_F1_measure(comm1, comm2_2)).split("=")[1].split(",")[0])
            # float_nf1 = float(str(nf1_clusters(comm1, comm2_2)).split("=")[1].split(",")[0])
            float_pur_Doc2Vec = purity_onAverage(comm1, comm2_2)
            NMI_Doc2Vec = round(float_NMI_Doc2Vec, 2)
            F1_Doc2Vec = round(float_F1_Doc2Vec, 2)
            # nf1 = round(float_nf1,2)
            pur_Doc2Vec = round(float_pur_Doc2Vec, 2)

            #Autoencoder
            float_NMI_Autoencoder = float(str(Overlapping_NMI(comm1, comm2_3)).split("=")[1].split(",")[0])
            float_F1_Autoencoder = float(str(overlapping_F1_measure(comm1, comm2_3)).split("=")[1].split(",")[0])
            # float_nf1 = float(str(nf1_clusters(comm1, comm2_2)).split("=")[1].split(",")[0])
            float_pur_Autoencoder = purity_onAverage(comm1, comm2_3)
            NMI_Autoencoder = round(float_NMI_Autoencoder, 2)
            F1_Autoencoder = round(float_F1_Autoencoder, 2)
            # nf1 = round(float_nf1,2)
            pur_Autoencoder = round(float_pur_Autoencoder, 2)

            str_TFIDF = '& TFIDF &' + str(NMI_TFIDF) + '&' + str(F1_TFIDF) + '&' + str(pur_TFIDF) +'\\\\'+'\n'
            str_Doc2Vec = '&& Doc2Vec &' + str(NMI_Doc2Vec) + '&' + str(F1_Doc2Vec) + '&' + str(pur_Doc2Vec) +'\\\\'+'\n'
            str_Autoencoder = '&& Autoencoder &' + str(NMI_Autoencoder) + '&' + str(pur_Autoencoder) + '&' + str(pur_Doc2Vec) +'\\\\'+'\n'

            k_cluster_string = k_cluster_string +cluster_str + str_TFIDF + str_Doc2Vec + str_Autoencoder + '\n'
            if k != 30:
                k_cluster_string = k_cluster_string + '\n' +'\cmidrule{2-6}'+ '\n'

        str_Vec = str_Vec + criterion_string + k_cluster_string + '\n\n'

    print(str_Vec)







    end = datetime.now()
    print("elapsed time %s" % (end - start))