#-*- coding: utf-8 -*-
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import numpy as np
import  pandas as pd
from sklearn.metrics import pairwise_distances
from collections import Counter


class Error(Exception):
    pass

class PortionTooSmallError(Error):
    """Raised when the there is no centers/centroids detected due to little contibution of the clusters, i.e., less than 20% of the given data in each cluster is ignored"""
    pass


def kmeans(X,n_clusters=2):
    model = KMeans(n_clusters,init='random',
    n_init=10, max_iter=300,
    tol=1e-04, random_state=0)
    # fit the model
    model.fit(X)
    # assign a cluster to each example
    y = model.predict(X)
    return  y

def kmeans_centers(X,n_clusters=2):
    model = KMeans(n_clusters,init='random',
    n_init=10, max_iter=300,
    tol=1e-04, random_state=0)
    # fit the model
    model.fit(X)

    counter = Counter(model.labels_)
    threshold = round(0.3 * X.shape[0])

    # assign a cluster to each example
    centers = [model.cluster_centers_[key] for key, val in counter.items() if val > threshold]
    secondTry = False
    #centers = model.cluster_centers_
    if len(centers) == 0:
        secondTry = True
        threshold = round(0.2 * X.shape[0])
        centers_secondTry = [model.cluster_centers_[key] for key, val in counter.items() if val > threshold]
        centers = centers_secondTry
    if secondTry:
        try:
            if len(centers_secondTry) == 0:
                raise PortionTooSmallError
        except PortionTooSmallError:
            print("Too diverse: too many topics for a relatively small number of given entries")
            print()



    return  centers

def best_k(X):
    range_n_clusters = range(3,20)
    best_k = 2
    maxSill = -1.1

    for n_clusters in range_n_clusters:

        # Initialize the clusterer with n_clusters value and a random generator
        # seed of 10 for reproducibility.
        clusterer = KMeans(n_clusters=n_clusters, random_state=10)
        cluster_labels = clusterer.fit_predict(X)

        # The silhouette_score gives the average value for all the samples.
        # This gives a perspective into the density and separation of the formed
        # clusters
        silhouette_avg = silhouette_score(X, cluster_labels)

        # print(silhouette_avg)
        if silhouette_avg > maxSill:
            maxSill = silhouette_avg
            best_k = n_clusters


        # print("For n_clusters =", n_clusters,
        #       "The average silhouette_score is :", silhouette_avg)
    print(best_k)
    return best_k

def close_to_center(X,cluster_text, centers,n_clusters):

    desc_list = []
    distances = pairwise_distances(cluster_text, centers,
                                   metric='cosine')

    ranking = np.argsort(distances, axis=0)

    df = pd.DataFrame({'text': X})
    for i in range(n_clusters):
        df['cluster_{}'.format(i)] = ranking[:, i]

    top_n = 1

    for i in range(n_clusters):
        #print('top_{} closest text to the cluster {} :'.format(top_n, i))
        topresult = df.nsmallest(top_n, 'cluster_{}'.format(i))[['text']].values
        if topresult.item(0) not in desc_list:
            desc_list.append(topresult.item(0))
    return desc_list


def kmeans_keySentences(X,nlp):
    X_transformer = np.concatenate([nlp(doc).vector.reshape(1, -1) for doc in X])
    n = best_k(X_transformer)
    centers_transformer = kmeans_centers(X_transformer,n)
    n = len(centers_transformer)
    keySent = close_to_center(X,X_transformer,centers_transformer,n)
    return keySent



def kmeans_labels(X,nlp,n_clusters=None):
    X_transformer = np.concatenate([nlp(doc).vector.reshape(1, -1) for doc in X])
    if n_clusters:
        model = KMeans(n_clusters, init='random',
                       n_init=10, max_iter=300,
                       tol=1e-04, random_state=0)
        # fit the model
        model.fit(X_transformer)
        # assign a cluster to each example
        y = model.predict(X_transformer)

    else:
        n_clusters = best_k(X_transformer)
        model = KMeans(n_clusters,init='random',
        n_init=10, max_iter=300,
        tol=1e-04, random_state=0)
        # fit the model
        model.fit(X_transformer)
        # assign a cluster to each example
        y = model.predict(X_transformer)
    return  y
