from skfeature.utility import construct_W
from skfeature.function.similarity_based import lap_score, SPEC
from skfeature.function.sparse_learning_based import MCFS, NDFS, RFS, UDFS
from skfeature.function.statistical_based import low_variance
import numpy as np



#FS: Similarity_base (Laplacian score and SPEC)
def feature_ranking(score):
    """
    Rank features in ascending order according to their laplacian scores, the smaller the laplacian score is, the more
    important the feature is
    """
    idx = np.argsort(score, 0)
    return idx

#Laplacian score
#returns indexes of the features ordered from min to max of LS
def features_LS(X):#, kwargs_W
    kwargs_W = {"metric": "euclidean", "neighbor_mode": "knn", "weight_mode": "heat_kernel", "k": 5, 't': 1}
    #construct affinity matrix which is required by Laplacian Score
    W = construct_W.construct_W(X, **kwargs_W)#
    #Compute and output the indexes of ranked features based on Laplacian score of each feature
    #the default is mode == "rank" which gets the features LP score and use sklearn.SelectKBest to rank them.
    #change the mode to mode = "index" to have the ranked list indexes only based on LP score and no further sklearn analysis
    ranked_features_idx = lap_score.lap_score(X, W=W)

    #Rank features in an ascending order according to laplacian scores and output the ranking index
    return ranked_features_idx

def filtered_features(remove_idx,features_dict):
    return [features_dict.get(i) for i in features_dict.keys() if i not in remove_idx]

# def remove_short_and_unimportant_features(feature_idx,features_dict):
#     off_features_idx = []
#     # feature elimination: too small or too big features, for example formulas or structural mistakes
#     for i in feature_idx:
#         stem_length = len(str(features_dict.get(i)))
#         if stem_length < 3 or stem_length > 61:
#             off_features_idx.append(i)
#
#     off_features_toBeRemoved = np.array(off_features_idx)
#     # removes k% of the remaning features from the ranking
#     featureListLength = len(feature_idx)
#     k = 0.1
#     n = int(k * featureListLength)
#     score_removeList = feature_idx[featureListLength - n:featureListLength]
#     print([features_dict.get(i) for i in features_dict.keys() if i in score_removeList])
#     removeList = np.unique(np.concatenate((off_features_toBeRemoved, score_removeList)))
#     return removeList

def remove_short_and_unimportant_features(feature_idx):
    # removes k% of the remaning features from the ranking
    featureListLength = len(feature_idx)
    #k = 0.1
    k = 0.20
    n = int(k * featureListLength)
    score_removeList = feature_idx[featureListLength - n:featureListLength]
    #print('to be removed from end of LP lis:\n')
    #print([features_dict.get(i) for i in features_dict.keys() if i in score_removeList])
    #removeList = np.unique(np.concatenate((off_features_toBeRemoved, score_removeList)))
    removeList = score_removeList

    return removeList


def get_selected_stem_features(method,X,features_dict):
    if method == "LP":
        feature_idx = features_LS(X)  # , **kwargs_W
    elif method == "SPEC":
        feature_idx = features_SPEC(X)
    elif method == "MCFS":
        feature_idx = features_MCFS(X)
    elif method == "NDFS":
        feature_idx = features_NDFS(X)
    elif method == "UDFS":
        feature_idx = features_UDFS(X)

    removeList = remove_short_and_unimportant_features(feature_idx)

    return filtered_features(removeList, features_dict)

def filtered_vectors(X,features_dict,method):
    if method == "LP":
        feature_idx = features_LS(X)  # , **kwargs_W
    elif method == "SPEC":
        feature_idx = features_SPEC(X)
    elif method == "MCFS":
        feature_idx = features_MCFS(X)
    elif method == "NDFS":
        feature_idx = features_NDFS(X)
    elif method == "UDFS":
        feature_idx = features_UDFS(X)


    removeList = remove_short_and_unimportant_features(feature_idx)

    print(filtered_features(removeList,features_dict))

    filtered_X = np.delete(X, removeList, axis=1)
    return filtered_X

#SPEC
#
def features_SPEC(X):
    #style can be set here in kwargs_W for 0 (use all eigenvalues), -1(use all except the 1st eigenvalue) and =>2(use the first k except 1st eigenvalue), default = 0
    kwargs_W = {"metric": "euclidean", "neighbor_mode": "knn", "weight_mode": "heat_kernel", "k": 5, 't': 1}
    kwargs = {'style': 0}
    # construct affinity matrix which is required by Laplacian Score
    W = construct_W.construct_W(X, **kwargs_W)  #
    # Compute and output the indexes of ranked features based on SPEC feature score for each feature
    # the default is mode == "rank" which gets the features LP score and use sklearn.SelectKBest to rank them.
    # change the mode to mode = "index" to have the ranked list indexes only based on LP score and no further sklearn analysis
    #mode == "raw" returns the spec scores and no index
    ranked_features_idx = SPEC.spec(X, **kwargs)

    # Rank features in an ascending order according to SPEC scores and output the ranking index
    return ranked_features_idx

def features_low_variance(X,t):
     X_new = low_variance.low_variance_feature_selection(X,threshold = t, mode = "index")
     return X_new

def features_MCFS(X):
    ranked_features_idx = MCFS.mcfs(X)
    return ranked_features_idx

def features_NDFS(X):
    ranked_features_idx = NDFS.ndfs(X,n_clusters=5)
    return ranked_features_idx

def features_UDFS(X):
    ranked_features_idx = UDFS.udfs(X)
    return ranked_features_idx


