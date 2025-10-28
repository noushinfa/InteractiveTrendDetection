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
import codecs
import re
import spacy
import collections
import Text_Preprocessing as tp
import  FeatureSelection as fs
import createDataset as dataset



#def ReutersID_fulltext_dict(fname,n):


#def get_category_address(catfile , cat_df):


def get_cat_slice(df,cat):
    sliced_df = df.loc[df.cats.str.contains(cat),:]
    return sliced_df

def get_ReutersID_fulltext(ad):
    ReutersID = ad.split("/")[1]

    filename_cat = "Reuters//" + ad

    f = codecs.open(filename_cat, 'r', 'utf-8-sig')
    article_fulltext = f.read()

    dict4df = {
        "ReutersID": ReutersID,
        "fulltext": article_fulltext
    }
    return dict4df

def catSliced_df(cat,n,df_cats):
    #cat = "sugar"
    mydf = get_cat_slice(df_cats, cat)
    sliced_df = mydf.head(n)
    ads = sliced_df["ad"].tolist()
    datalst = [get_ReutersID_fulltext(ad) for ad in ads]
    mySliceddf = pd.DataFrame(datalst).reset_index()

    return mySliceddf

def number_of_features(cat_df):

    data_tuples = list(zip(cat_df['ReutersID'], cat_df['fulltext']))
    X_and_features = tp.data_to_np_TFIDF_Vector_features_tuples(data_tuples)
    #X = X_and_features[0]
    features_dict = X_and_features[1]


    return len(features_dict.keys())




if __name__ == '__main__':
    filename = "Reuters//cats.txt"
    colnames = ['ad','cats']
    df_cats = pd.read_csv(os.getcwd() + r'\\' + filename, sep='^([^,]+),',engine='python',usecols=[1,2],names=colnames )

    cat = "coffee"
    numbers = range(10,110,10)
    print(cat)
    for n in numbers:

        cat_df = catSliced_df(cat, n, df_cats)


        dataset_list = cat_df['fulltext'].tolist()
        ft = " . ".join(dataset_list)
        print("#terms in dataset: {}".format(len(ft.split(" "))))


        num_features = number_of_features(cat_df)
        print(num_features)





