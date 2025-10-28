import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
import pandas as pd
import readData as rd
from datetime import datetime
import nltk
from nltk.stem.snowball import SnowballStemmer
import networkx as nx
import matplotlib.pyplot as plt
import os
from scipy import sparse


def plt_g(g,title):
    H = g #nx.subgraph(G, H_nodes)
    plt.figure(figsize=(10, 6))
    plt.title(title)
    pos = nx.spring_layout(H, k=0.8)
    color = 'lightgreen'
    # if brand == 'Lavazza':
    #     color = 'lightpink'
    # elif brand == 'Jacobs':
    #     color = 'lightgreen'
    # elif brand == 'Dallmayr':
    #     color = 'lightyellow'
    # elif brand == 'Tchibo':
    #     color = '#A08962'

    nx.draw(H, pos, with_labels=True, width=0.4,
            node_color=color, node_size=400,edge_color='lightpink')

    #plt.savefig('Graphs\\DE\\' + title + ".png")
    plt.savefig('Graphs\\EN\\For_thesis\\' + title + ".png")
    plt.show()


# load the graph
def buildingGraph(mat,featuresdict,limit):
    mynodes = []
    g = nx.Graph()
    myRange = range(0,mat.shape[0])
    myList = list(myRange)
    g.add_nodes_from(myList)

    for i in myRange:
        for j in myRange:
            # if mat[i, j] > limit:#300:#60:
            #     g.add_edge(i,j)
            #     mynodes.append(i)
            #     mynodes.append(j)
            if limit < mat[i, j] :#< 50:
                g.add_edge(i,j)
                mynodes.append(i)
                mynodes.append(j)

    H_nodes = np.unique(mynodes)
    H = nx.subgraph(g, H_nodes)
    #mapping nodes indexes to feature names
    mapping = {i: featuresdict[i] for i in list(g.nodes)}
    H_updated = nx.relabel_nodes(H, mapping)

    return H_updated

def remove_stopwords(tokens):
    # English stopword nltk
    #stopwords = nltk.corpus.stopwords.words('german')#english
    stopwords = nltk.corpus.stopwords.words('english')  # english

    filename = "stop_words_english_countwordsfree.csv"
    df = pd.read_csv(os.getcwd() + r'\\' + filename, names=['stopwords']).drop_duplicates()
    mystopwords = df['stopwords'].tolist()

    stopwords.extend(mystopwords)

    # stopwords.append('newWord')
    filtered_tokens = [i for i in tokens if i not in stopwords]
    return filtered_tokens



def tokenize(text):
    text = text.lower()
    #tokens = nltk.RegexpTokenizer(r"\w+").tokenize(text)
    tokens = nltk.RegexpTokenizer(r'[a-zA-Z]{3,30}').tokenize(text)
    tokens = remove_stopwords(tokens)
    stems = []
    stemmer = SnowballStemmer("english", ignore_stopwords=True)#SnowballStemmer("english")
    for item in tokens:
        stems.append(stemmer.stem(item))#PorterStemmer()
    return stems

def get_feature_frequency_dict(docs):
    tuples_lst = []
    vectorizer = CountVectorizer(tokenizer=tokenize, ngram_range=(1, 1))  # default unigram model #
    X = vectorizer.fit_transform(docs)

    X = X.toarray()

    featurenames = vectorizer.get_feature_names()
    freq_lat = X.sum(axis=0)

    for i, v in enumerate(featurenames):
        tuples_lst.append((i,v,freq_lat[i]))

    featurenames_df = pd.DataFrame(tuples_lst, columns=['feature_index', 'feature', 'total_freq'])
    return  featurenames_df

def get_feature_Documentfrequency_df(docs):
    tuples_lst = []
    vectorizer = CountVectorizer(tokenizer=tokenize, ngram_range=(1, 1))  # default unigram model #
    X = vectorizer.fit_transform(docs)
    X[X >= 1] = 1  # avoiding extra within-text cooccurence (see below)
    #X[X < 1] = 0

    X = X.toarray()

    featurenames = vectorizer.get_feature_names()
    freq_lat = X.sum(axis=0)
    for i, v in enumerate(featurenames):
        tuples_lst.append((i, v, freq_lat[i]))

    featurenames_df = pd.DataFrame(tuples_lst, columns=['feature_index', 'feature', 'total_DocumentFrequency'])
    featurenames_df = featurenames_df.sort_values(by=['total_DocumentFrequency'], ascending=False)
    # sliced_df = featurenames_df.loc[featurenames_df['total_DocumentFrequency'] > 15, :]
    # sliced_featurenames = sliced_df["feature"].tolist()
    # sliced_featureidx = sliced_df["feature_index"].tolist()
    # X = X[:,sliced_featureidx]

    return featurenames_df

def cooccurence_matrix_docFreq(docs):
    tuples_lst = []
    vectorizer = CountVectorizer(tokenizer=tokenize, ngram_range=(1, 1))  # default unigram model #
    X = vectorizer.fit_transform(docs)
    X[X > 0] = 1  # avoiding extra within-text cooccurence (see below)
    #X[X < 1] = 0

    X = X.toarray()

    featurenames = vectorizer.get_feature_names()
    freq_lat = X.sum(axis=0)
    for i, v in enumerate(featurenames):
        tuples_lst.append((i, v, freq_lat[i]))

    featurenames_df = pd.DataFrame(tuples_lst, columns=['feature_index', 'feature', 'total_DocumentFrequency'])
    featurenames_df = featurenames_df.sort_values(by=['total_DocumentFrequency'], ascending=False)
    sliced_df = featurenames_df.loc[(featurenames_df['total_DocumentFrequency'] > 15) & (featurenames_df['total_DocumentFrequency'] < 1000), :]
    #sliced_df = featurenames_df.loc[featurenames_df['total_DocumentFrequency'] > 15, :]

    sliced_featurenames = sliced_df["feature"].tolist()
    sliced_featureidx = sliced_df["feature_index"].tolist()
    X = X[:,sliced_featureidx]
    X = sparse.csr_matrix(X)

    Xc = (X.T * X)  # co-occurrence matrix in sparse csr format
    Xc.setdiag(0)  # fill same word cooccurence to 0

    #densed_Xc = Xc
    densed_Xc = Xc.todense()
    return [densed_Xc, sliced_featurenames]


def cooccurence_matrix(docs):
        vectorizer = CountVectorizer(tokenizer=tokenize,ngram_range=(1, 1))  # default unigram model #
        X = vectorizer.fit_transform(docs)

        featurenames = vectorizer.get_feature_names()
        featurenames_dict = {}
        for i, v in enumerate(featurenames):
                featurenames_dict.update({i: v})


        X[X >= 1] = 1 # avoiding extra within-text cooccurence (see below)
        X[X < 1] = 0

        Xc = (X.T * X) # co-occurrence matrix in sparse csr format
        Xc.setdiag(0) # fill same word cooccurence to 0
        densed_Xc = Xc.todense()
        return [densed_Xc,featurenames_dict]

if __name__ == '__main__':
        start = datetime.now()
        #docs = ['körperlichen abwechslung  klimaanlage  um diesen druck stand halten zu können braucht man die richtige <em>work</em> <em>life</em> <em>balance</em>. die sehnsucht nach der richtigen balance zwischen spannung und entspannung ist groß jedoch für die mitarbeiterinnen einer bewegten yoga pause  fördert die konzentration  fördert eine gesunde <em>work</em> <em>life</em> <em>balance</em>  schult den achtsamen umgang mit seinemihrem körper  reduziert resultierend krankenstände burnoutprävention bewegungamarbeitsplatz schulterschmerzenloswerden ichunterstützemeinemitarbeiter yogapractice <em>worklifebalance</em>','this cat good','cat good shit man']

        df_total = rd.read_table()
        category = "Engine"
        mediaSegment = "Pictures"

        docs = rd.data_category_perSegment(df_total, category, mediaSegment)
        print(len(docs))

        coocc_featuresdict = cooccurence_matrix(docs)
        coocc = coocc_featuresdict[0]
        features_dict = coocc_featuresdict[1]



        coocc_tuples_list = []
        number_of_features = coocc.shape[0]
        print(number_of_features)
        for i in range(number_of_features):
                for j in range(number_of_features):
                        num_coooc = coocc[i,j]
                        coocc_tuples_list.append((features_dict[i],features_dict[j],num_coooc))

        df = pd.DataFrame(coocc_tuples_list, columns=['feature_i', 'feature_j', 'num_coooc'])
        df_sorted = df.sort_values('num_coooc', ascending=False)
        k = 300
        df_top_k = df_sorted[:k]

        print(df_top_k)

        end = datetime.now()
        print('elapsed time %s' % (end - start))


