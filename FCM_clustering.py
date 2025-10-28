import numpy as np
from fcmeans import FCM
from matplotlib import pyplot as plt
import os
import sys
import codecs
import pandas as pd
from datetime import datetime
import numpy as np
import json
import codecs
import re
# from Feature_Selection import FeatureSelection as fs, Text_Preprocessing as tp
# from datetime import datetime
# import Summarizer as Summ


def FCM_X(X, k):#,centers
    fcm = FCM(n_clusters=k,  max_iter=300,  shuffle=False, random_state=42 )#centers=centers,
    fcm.fit(X)

    return fcm

def FCM_cluster_labels(fcm,X):
    fcm_labels = fcm.predict(X)
    return fcm_labels

def FCM_cluster_softlabels(fcm,X):
    fcm_softlabels = fcm.soft_predict(X)
    return fcm_softlabels

def FCM_cluster_centers(fcm):
    fcm_centers = fcm.centers
    return fcm_centers

def getDocs(cluster_Doc_IDs,data_tuples):
    docs = [tuple[1] for tuple in data_tuples if tuple[0] in cluster_Doc_IDs]
    return docs

def getDocTuples(cluster_Doc_IDs,data_tuples):
    tuples = [tuple for tuple in data_tuples if tuple[0] in cluster_Doc_IDs]
    return tuples


if __name__ == '__main__':
    start = datetime.now()

    xlscol = ["Doc_ID", "content", "aspect", "Category", "mediaSegment", "score"]
    filename = "De_BEV_155k_hits_v0.csv"#"BEV_155k_hits_v3.csv"
    df_total = pd.read_csv(os.getcwd() + r'\\' + filename, sep=',').drop_duplicates()  # , usecols=xlscol,"Charging",
    #"Engine", "Sound" , "Design", "Aerodynamics", "Materials", "Vehicle performance", "Charging", "Software", "UX / UI", "ease-of-use","Connectivity","Gadgets","Navigation"
    categories = ["Engine", "Sound" , "Design", "Aerodynamics", "Materials", "Vehicle performance", "Charging", "Software", "UX / UI", "ease-of-use","Connectivity","Gadgets","Navigation"]
    for category in categories:
        print("category: {}\n\n".format(category))

        df = df_total.loc[(df_total['Category'] == category), ['Doc_ID', 'content',"aspect","Category","mediaSegment"]]


        # read data on the category/topic
        # xlscol = ['Doc_ID', 'content']
        # filename = "EN_df_engine_mitPunkt.csv"#"EN_df_engine_mitPunkt.csv"  # "ubermetrics_BEV_82k.csv"
        # # data = pd.read_csv(filename, usecols=xlscol, sep=';').drop_duplicates()
        # df = pd.read_csv(os.getcwd() + r'\\' + filename, sep=',').drop_duplicates()

        mediaSegments = np.unique(df["mediaSegment"].tolist())
        print(mediaSegments)
        topic = category
        filename = category
        if category == "UX / UI":
            filename = "UX"
        data_file = codecs.open("Summarized_categories/" + 'DE_Summarized_' + filename + '.csv', 'a', 'utf-8-sig')
        head = 'Category;mediaSegment;cluster_ID;Doc_IDs;Cluster_Summarization;Summarization_Score\n'
        data_file.write(head)

        for mediaSegment in mediaSegments:
            #mediaSegment = "Comments"

            print(mediaSegment)
            df_mediaSegment = df.loc[(df['mediaSegment'] == mediaSegment), :]
            print(len(df_mediaSegment.index))
            if len(df_mediaSegment.index) < 50:
                continue

            top_k = 100
            topRanked_k = 20
            if len(df_mediaSegment.index) > 300:
                top_k = 300
                topRanked_k = 30
            elif len(df_mediaSegment.index) < 100:
                top_k = len(df_mediaSegment.index)
                topRanked_k = 10

            df_mediaSegment_top = df_mediaSegment.head(top_k)
            #print(df_mediaSegment_top.Doc_ID)

            data_tuples = list(zip(df_mediaSegment_top.Doc_ID, df_mediaSegment_top.content))
            topRanked_df = df_mediaSegment_top.head(topRanked_k)
            data_tuples_topRanked = list(zip(topRanked_df.Doc_ID, topRanked_df.content))

            #print(data_tuples_topRanked)
            X_and_features_topRanked = tp.data_to_np_TFIDF_Vector_features_tuples(data_tuples_topRanked)
            X_topRanked = X_and_features_topRanked[0]
            features_dict_topRanked = X_and_features_topRanked[1]


            # get top IR ranked documents features
            method = 'LP'
            filteredFeatures = fs.get_selected_stem_features(method, X_topRanked, features_dict_topRanked)

            # filteredFeatures = features_dict_topRanked.values()

            # print("Features after LP:\n")
            #
            # print(filteredFeatures)
            # print(len(filteredFeatures))

            # pass features as vocabulary -with setting your consistent tokenizer- to the X-big vectorizer
            X_and_features = tp.get_TFIDF_Vector_features_vocabGiven(data_tuples, filteredFeatures)
            X = X_and_features[0]
            features_dict = X_and_features[1]

            k = 5
            fcm = FCM_X(X, k)
            X_labels = FCM_cluster_labels(fcm,X)




            X_softlabels = FCM_cluster_softlabels(fcm)
            #print(X_softlabels)

            labels = np.unique(X_labels)


            for label in labels:
                cluster_indexes = [i for i,l in enumerate(X_labels) if l == label]
                cluster_Doc_IDs = [tuple[0] for i,tuple in enumerate(data_tuples) if i in cluster_indexes]
                print(label)
                print(cluster_Doc_IDs)
                print("\n\n\n")
                cluster_ID = str(topic)+"_"+str(mediaSegment)+"_"+str(label)
                infoTuple = (topic,mediaSegment,cluster_ID)
                tuples = getDocTuples(cluster_Doc_IDs, data_tuples)
                #print("Text_aslist {}".format(Text_aslist))
                Summ.summarizer_normalized(tuples, data_file,infoTuple)




            centers = FCM_cluster_centers(fcm)
            #print(centers)

    end = datetime.now()
    print('elapsed time %s' % (end - start))








    # n_samples = 30
    #
    # # X = np.concatenate((
    # #     np.random.normal((-2, -2), size=(n_samples, 2)),
    # #     np.random.normal((2, 2), size=(n_samples, 2))
    # # ))
    #
    # X = np.array([[1, 3,0,0], [4,2 ,0,0],[0,0,1,3],[0,0,2,4],[2,2,2,2]])
    # print(X)
    #
    # fcm = FCM(n_clusters=2)
    # fcm.fit(X)
    #
    #
    # # outputs
    # fcm_centers = fcm.centers
    # fcm_labels = fcm.predict(X)
    # print(fcm_labels)
    #
    # fcm_softlabels = fcm.soft_predict(X)
    # print(fcm_softlabels)
    #
    # # plot result
    # f, axes = plt.subplots(1, 2, figsize=(11,5))
    # axes[0].scatter(X[:,0], X[:,1], alpha=.1)
    # axes[1].scatter(X[:,0], X[:,1], c=fcm_labels, alpha=.1)
    # axes[1].scatter(fcm_centers[:,0], fcm_centers[:,1], marker="+", s=500, c='w')
    # #plt.savefig('images/basic-clustering-output.jpg')
    # plt.show()
    #
    #
