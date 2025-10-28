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
import readJSON as readjsonData
import Plotting
import re
import string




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

def tokens_without_duplicates(tokens,dataOnTopic):
    res=[]
    for x in tokens:
        if x not in res:
            res.append(x)
    tokens_noDuplicate = res
    #tokens_noDuplicate.extend(n_gram_finder(dataOnTopic))
    return tokens_noDuplicate

def dfreq(token,listOfData):
    killpunctuation = str.maketrans('', '', string.punctuation)
    fr = 0
    for comment in listOfData:
        word = re.sub(r"[-()\"#/@;:<>{}\-=~|.+?,]","",token)
        word = word.translate(killpunctuation)
        s = comment.lower()
        if re.search(r'\b' + word.lower() + r'\b', s):
            fr = fr + 1

    return fr

def DF_counter(tokens_noDuplicate,listOfData):
    myCounter = {}

    for token in tokens_noDuplicate:
        myCounter.update({token : dfreq(token,listOfData)})

    return myCounter

def clean_text(tweet,stopwords):
    if type(tweet) == np.float:
        return ""
    temp = tweet.lower()
    temp = re.sub("'", "", temp) # to avoid removing contractions in english
    temp = re.sub("@[A-Za-z0-9_]+","", temp)
    temp = re.sub("#[A-Za-z0-9_]+","", temp)
    temp = re.sub(r'http\S+', '', temp)
    temp = re.sub('[()!?]', ' ', temp)
    temp = re.sub('\[.*?\]',' ', temp)
    temp = re.sub("[^a-z0-9]"," ", temp)
    temp = temp.split()
    temp = [w for w in temp if not w in stopwords]
    temp = " ".join(word for word in temp)
    return temp

if __name__ == '__main__':

    theme_terms= ["material"]
    fname = 'ContactlensesresultSet.dat'
    blacklist = ["claim","use","material","claims","uses","materials","claimed","claiming"]  # Blacklist of words to be filtered out
    blacklist.extend(theme_terms)
    print(blacklist)


    with open(fname, encoding="utf8") as myfile:
        df = readjsonData.database2allSnippets(readjsonData.Json2DF(myfile))

    dfclaims = df.CLMEN.tolist()
    print(len(dfclaims))

    df_snippet = readjsonData.my_snippets_dataframe(theme_terms, df)
    X = df_snippet.CLMEN.tolist()
    print(len(X))
    #print(X)
    cleaned_X = []
    for entry in X:
        cleaned_entry = clean_text(entry, blacklist)

        # for word in blacklist:
        #     cleaned_entry = cleaned_entry.replace(" " + word + " ", " ")

        cleaned_X.append(cleaned_entry)


    index = range(0,len(cleaned_X))
    df_snippet.reset_index(inplace = True)

    print(cleaned_X)
    # df_snippet = df_snippet.rename(columns={'index': 'dataset_allsnippets_index'})
    df_snippet = df_snippet.drop('index', axis=1)


    #preparing embedding vectors
    language = "en"
    nlp = rd.loading_langugaemodel(language)
    #Clustering

    labels = Clustering.kmeans_labels(cleaned_X,nlp,n_clusters=14)
    group_indx = pd.Series(range(len(labels))).groupby(labels, sort=False).apply(list).tolist()
    print(labels)
    numberOfClusters = len(group_indx)


    #df for each cluster, all in a list
    groupDFlist = []
    for group in group_indx:
        mysortedDF = df_snippet.loc[group, :].sort_values(by="AD")
        groupDFlist.append(mysortedDF)

        cluster = mysortedDF['CLMEN'].tolist()
        print(len(cluster))
        # print(cluster)
        tokens = rd.noun_adjective_tokenizer(language, cluster, nlp)
        tokens_noDuplicate = tokens_without_duplicates(tokens, cluster)
        counter_noun = Counter(DF_counter(tokens_noDuplicate, cluster))
        print(counter_noun)#.most_common(10)

    #For each cluster a trend is plotted
    for c in range(numberOfClusters):
        cluster_name = "cluster "+str(c)
        cluster_dates = groupDFlist[c]['AD']

        df_original = df_dates_Counter(cluster_dates)
        df_trend = df_for_smoothedTrend(df_original)
        Plotting.plot_Trend(df_trend['timestamps'],df_trend['value'],cluster_name)

        ##detecting trend situation for the seconf half of dates - can be eddited for the last 5 years
        trend_situation = TimeSeriesAnalysis.trend_in_recent_n_years(df_trend)
        print(trend_situation)

    #the trends on the intersections/new technology
    for i in range(0,numberOfClusters):
        for j in range(0,numberOfClusters):
            if i == j:
                continue
            if i == numberOfClusters-1:
                break
            Cluster_i_df = groupDFlist[i]
            print(Cluster_i_df)
            set1 = set(Cluster_i_df.PN.tolist())
            set2 = set(groupDFlist[j].PN.tolist())
            common_set = set1.intersection(set2)
            pattern = '|'.join(common_set)
            common_AD = Cluster_i_df.loc[((Cluster_i_df['PN']).str.contains(pattern)),'AD']
            cluster_dates = common_AD.tolist()
            cluster_name = 'cluster '+str(i)+' , '+str(j)
            print('{} and {}:\n{}'.format(i,j,common_AD))
            df_original = df_dates_Counter(cluster_dates)
            df_trend = df_for_smoothedTrend(df_original)
            Plotting.plot_Trend(df_trend['timestamps'], df_trend['value'], cluster_name)





    # for group in group_indx:
    #     group_df = df_snippet.loc[group,:]
    #     print(group_df)

