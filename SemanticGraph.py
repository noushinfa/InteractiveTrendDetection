#-*- coding: utf-8 -*-
#installation: python -m spacy download zh_core_web_lg
import spacy
import pandas as pd
import numpy as np
import collections
import os
import networkx as nx
import matplotlib.pyplot as plt
import readData
from collections import OrderedDict


from scipy.spatial.distance import euclidean, pdist, squareform
'''
#reading data
cols = [13,14]
excel_data_df = pd.read_excel(os.getcwd()+r'\VerbData.xlsx', sheet_name='A1', usecols=cols). dropna()
#print(excel_data_df.columns.ravel())
F16List=excel_data_df['F16']
F17List=excel_data_df['F17']

excelList = F16List + F17List
x=np.array(excelList)

data=''
for sentence in x:
    data=data+'。'+sentence

nlp = spacy.load("zh_core_web_lg")
doc = nlp(data)

#Tokenization
tokens=[]
for token in doc:
    if token.pos_=='NOUN':
        tokens.append(token.text)

counter=collections.Counter(tokens)
'''
def counter_reducer(counter):
    rareWordsList = []
    for key, val in counter.items():
        if val == 1:
            rareWordsList.append(key)
    for word in rareWordsList:
        del counter[word]

    return counter



def find_features(counter):
    counter = counter_reducer(counter)

    npval = np.array(list(counter.values()))
    ave = npval.mean()

    myDict = {key:val for key, val in counter.items() if val > ave}
    features=list(dict.fromkeys(myDict))
    return  features

#features = find_features(counter)

# Similarity Matrix
def similarity_func(u, v,nlp):
    doc1 = nlp(u)
    doc2 = nlp(v)
    if(doc1.has_vector and doc2.has_vector):
        return doc1.similarity(doc2)

    return 0.0

def similarity_matrix(features,nlp,lang):
    matrix = []
    for term1 in features:
        matrix_row = []
        for term2 in features:
            if lang == 'de':
                sim = similarity_func(term1.capitalize(), term2.capitalize(), nlp)
            else:
                sim = similarity_func(term1, term2, nlp)
            matrix_row.append(sim)
        matrix.append(matrix_row)

    mat = np.array(matrix)
    return mat

#mat = similarity_matrix(features)

#similarity matrix as DataFrame
#collectionMean = mat.mean()
def SimilarityMatrixDataFrame(mat,features):
    df = pd.DataFrame(mat, columns=features, index=features)
    return df


# load the graph
def buildingGraph(mat):
    g = nx.Graph()
    myRange = range(0,mat.shape[0])
    myList = list(myRange)
    g.add_nodes_from(myList)

    for i in myRange:
        for j in myRange:
            if mat[i][j] > 0.40:
                g.add_edge(i,j)
    return g
#g = buildingGraph(mat)

#high Traffic Terms
def highTrafficTerms(g,features):

    degList = list(g.degree())
    #print(g.edges())
    #print(degList)
    degree_average = np.array([item[1] for item in degList]).mean()
    #print(degree_average)
    highTrafficNodes = [item[0] for item in degList if item[1] > degree_average]
    #print(highTrafficNodes)
    highTrafficTerms = [features[i] for i in highTrafficNodes]
    #print('highTrafficTerms: {}'.format(highTrafficTerms))
    return highTrafficTerms


#Girvan-Newman method for community detection
def edge_to_remove(graph):
  G_dict = nx.edge_betweenness_centrality(graph)
  edge = ()

  # extract the edge with highest edge betweenness centrality score
  for key, value in sorted(G_dict.items(), key=lambda item: item[1], reverse = True):
      edge = key
      break

  return edge

def girvan_newman(graph):
    # find number of connected components
    sg = nx.connected_components(graph)
    sg_count = nx.number_connected_components(graph)

    while(sg_count == 1):
        graph.remove_edge(edge_to_remove(graph)[0], edge_to_remove(graph)[1])
        sg = nx.connected_components(graph)
        sg_count = nx.number_connected_components(graph)

    return sg

# find communities in the graph
#c = girvan_newman(g.copy())

# find the nodes forming the communities
#node_groups = []

#for i in c:
#    node_groups.append(list(i))

#print(node_groups)


def stronglyConnectedNodes(subgraph):
    """
    Strongly Connected Graphs: A graph in which there's an edge in between every pair of nodes
    This function detects the strongly connected sub graphs with at least three nodes in a given graph.

    :param subgraph: a networkx graph
    :return: list of nodes of the strongly connected subgraph in the given graph

    """
    scgNodesList = []
    Gc = max(nx.strongly_connected_components(subgraph), key=len)

    return  scgNodesList
def sorted_frequency_dict(nodes_lst,counter,features):
    HFterm_dict = {}
    for i in nodes_lst:
        featfreq = counter[features[i]]
        featTerm = features[i]
        HFterm_dict.update({featTerm:featfreq})
    HFterm_sorted_dict = {k: v for k, v in sorted(HFterm_dict.items(), key=lambda item: item[1],reverse=True)}
    # frequencyDict = OrderedDict()
    # for k, v in sorted(HFterm_dict.items(), key=lambda item: item[1], reverse=True):
    #     frequencyDict[k] = v
    #
    # return frequencyDict
    return HFterm_sorted_dict



def find_Labels(node_groups,counter,features,g,lang):
    labels = []
    uselessTerms = []
    pendingList = []
    labels_from_subgraph = []
    npval = np.array(list(counter.values()))
    # min = 2 * (npval.mean())
    #print(min)
    for group in node_groups:
        labels_p1 = []
        labels_p2 = []
        groupTerms = [features[i] for i in group]
        #importantGroupTerms.append(groupTerms)
        if len(group) == 1:
            pterm = features[group[0]]
            if lang == 'zh':
                labels.append(pterm)

            elif len(pterm) > 2:
                labels.append(pterm)


        elif len(group) == 2:
            term1 = features[group[0]]
            term2 = features[group[1]]
            if counter[term1] >= counter[term2]:
                labels.append(term1)
            else:
                labels.append(term2)

        elif len(group) > 2:
            #connectedGraph3NodesPlus.append(group)
            CliquesNodes = []
            G = g.subgraph(group)
            # labels_p1 = highTrafficTerms(G,features)
            # print('highTrafficTerms {}'.format(labels_p1))
            # graph = nx.DiGraph(G)
            cliqueList = list(nx.find_cliques(G))


            # print(cliqueList)
            for clique in cliqueList:
                if len(clique) > 2:
                    relatedTerms = sorted_frequency_dict(clique,counter,features)
                    #print('sorted clique: {}'.format(relatedTerms))


                    labels_p2.append(list(relatedTerms)[0])
                    # # finding the useless clique (The clique in which all the nodes have low frequency)
                    # firstfreq = next(iter(relatedTerms.values()))
                    # if firstfreq < min:
                    #     #print(list(relatedTerms))
                    #     uselessTerms.extend(list(relatedTerms))
            #print(pendingList)
            #print('the combination: ')
            labels_from_subgraph = set(labels_p2)# + labels_p1)
            if len(cliqueList) == 0:
                labels_p1 = highTrafficTerms(G, features)
                labels_from_subgraph = set(labels_p2) + labels_p1
            print(labels_from_subgraph)
        labels.extend(labels_from_subgraph)
    return labels

#print('importantGroupTerms: {}'.format(importantGroupTerms))
#finalListOfLabels = set(find_Labels(node_groups,features))
#print('LABELS : {}'.format(finalListOfLabels))



def Graph_of_Labels(node_groups,counter,features,g,mat,lang):
    GD = nx.DiGraph()
    GDlist = []
    GDlist_copy = []
    labels = []
    uselessTerms = []
    npval = np.array(list(counter.values()))
    min = 2*(npval.mean())

    for group in node_groups:
        labels_p1 = []
        labels_p2 = []
        groupTerms = [features[i] for i in group]
        #importantGroupTerms.append(groupTerms)
        if len(group) == 1:
            pterm = features[group[0]]
            if lang == 'zh':
                GDlist.append(pterm)

            elif len(pterm) > 2:
                GDlist.append((pterm,pterm))


        # elif len(group) == 2:
        #     term1 = features[group[0]]
        #     term2 = features[group[1]]
        #     if counter[term1] >= counter[term2]:
        #         labels.append(term1)
        #     else:
        #         labels.append(term2)

        elif len(group) == 2:
            term1 = features[group[0]]
            term2 = features[group[1]]
            term1freq = counter[term1]
            term2freq = counter[term2]
            if term1freq >= term2freq:
                diff = term1freq - term2freq
                if diff >= (0.15 * term1freq):
                    GDlist.append((term2, term1))
                else:
                    GDlist.append((term2, term1))
                    GDlist.append((term1, term2))

            else:
                diff = term2freq - term1freq
                if diff >= (0.15 * term2freq):
                    GDlist.append((term1, term2))
                else:
                    GDlist.append((term2, term1))
                    GDlist.append((term1, term2))


        elif len(group) > 2:

            # CliquesNodes = []
            # G = g.subgraph(group)
            # cliqueList = list(nx.find_cliques(G))
            # connectedGraph3NodesPlus.append(group)
            CliquesNodes = []
            G = g.subgraph(group)
            # labels_p1 = highTrafficTerms(G,features)
            # print(labels_p1)
            # graph = nx.DiGraph(G)
            cliqueList = list(nx.find_cliques(G))


            # connected communities without a clique (with size of 3 or more)
            count = 0
            for clique in cliqueList:
                if len(clique) > 2:
                    count = count + 1
            # Here the node with the highest degree is taken from the community without clique as a topic

            if count == 0:
                degrreOfgroup = [G.degree(node) for node in group]
                maxDegree = max(degrreOfgroup)
                topics = [features[group[index]] for index, deg in enumerate(degrreOfgroup) if deg == maxDegree]
                if len(topics) == 1:
                    mainTopic = topics[0]
                else:
                    maxcnt = 0
                    for topword in topics:
                        freofword = counter[topword]
                        if freofword > maxcnt:
                            maxcnt = freofword
                            mainTopic = topword
                for node in group:
                    indexOfmainTopic = features.index(mainTopic)
                    if g.has_edge(indexOfmainTopic, node):
                        GDlist.append((features[node], mainTopic))
            else:
                for clique in cliqueList:

                    if len(clique) > 2:
                        relatedTerms = sorted_frequency_dict(clique,counter,features)
                        # finding the useless clique (The clique in which all the nodes have low frequency)
                        firstfreq = next(iter(relatedTerms.values()))
                        if firstfreq < min:
                            uselessTerms.extend(list(relatedTerms))
                            #print(uselessTerms)
                            continue

                        #print(relatedTerms)
                        relatedTerms_list = list(relatedTerms.items())
                        #meaningfulDiff = relatedTerms_list[0][1] - relatedTerms_list[1][1]
                        meaningfulDiff = 1000000

                        endpoint = len(relatedTerms_list)
                        endpoint_i = 1

                        meaningfullDistance_flag = False
                        #firstTerm = relatedTerms_list[0][0]

                        for i in range(0,endpoint_i):
                            for j in range (i+1,endpoint):
                                t1 = relatedTerms_list[i][0]
                                t2 = relatedTerms_list[j][0]
                                if meaningfullDistance_flag:
                                    if mat[features.index(t1)][features.index(t2)] > 0.81:
                                        GDlist.extend([(t1, t2), (t2, t1)])
                                        continue
                                    elif meaningfulDiff-1 < relatedTerms_list[i][1] - relatedTerms_list[j][1]:
                                        if meaningfulDiff-1 < relatedTerms_list[i+1][1] - relatedTerms_list[j][1]:
                                            GDlist.extend([(t2, relatedTerms_list[i+1][0])])
                                            continue
                                        else:
                                            GDlist.extend([(t2, t1)])
                                            continue
                                if mat[features.index(t1)][features.index(t2)] > 0.81:
                                    GDlist.extend([(t1,t2),(t2,t1)])
                                else:
                                    meaningfulDiff = relatedTerms_list[i][1] - relatedTerms_list[j][1]
                                    GDlist.extend([(t2, t1)])
                                    meaningfullDistance_flag = True

                        # #finding the useless clique (The clique in which all the nodes have low frequency)

                #removing useless terms from
                uselessTerms_set = set(uselessTerms)
                GDlist_set = set(GDlist)

                GDlist_copy = GDlist_set.copy()


                for item in GDlist_set:
                    for uterm in uselessTerms_set:
                        if uterm in item:
                            if item in GDlist_copy:
                                GDlist_copy.remove(item)


    return  GDlist_copy



def Graph_of_topics(node_groups,counter,features,g,mat,lang):
    GD = nx.DiGraph()
    GDlist = []
    labels = []
    uselessTerms = []
    npval = np.array(list(counter.values()))

    for group in node_groups:
        labels_p1 = []
        labels_p2 = []
        groupTerms = [features[i] for i in group]
        #importantGroupTerms.append(groupTerms)
        if len(group) == 1:
            pterm = features[group[0]]
            if lang == 'zh':
                labels.append(pterm)

            elif len(pterm) > 2:
                labels.append(pterm)


        elif len(group) == 2:
            term1 = features[group[0]]
            term2 = features[group[1]]
            term1freq = counter[term1]
            term2freq = counter[term2]
            if term1freq >= term2freq:
                diff = term1freq - term2freq
                if diff >= (0.15 * term1freq):
                    GDlist.append((term2, term1))
                else:
                    GDlist.append((term2, term1))
                    GDlist.append((term1, term2))

            else:
                diff = term2freq - term1freq
                if diff >= (0.15 * term2freq):
                    GDlist.append((term1, term2))
                else:
                    GDlist.append((term2, term1))
                    GDlist.append((term1, term2))




        elif len(group) > 2:
            #connectedGraph3NodesPlus.append(group)
            CliquesNodes = []
            G = g.subgraph(group)
            #labels_p1 = highTrafficTerms(G,features)
            #print(labels_p1)
            # graph = nx.DiGraph(G)
            cliqueList = list(nx.find_cliques(G))
            #connected communities without a clique (with size of 3 or more)
            count = 0
            for clique in cliqueList:
                if len(clique) > 2:
                    count = count +1
            #Here the node with the highest degree is taken from the community without clique as a topic
            if count == 0:
                degrreOfgroup = [G.degree(node) for node in group]
                maxDegree = max(degrreOfgroup)
                topics = [features[group[index]] for index,deg in enumerate(degrreOfgroup) if deg == maxDegree]
                if len(topics) == 1:
                    mainTopic = topics[0]
                else:
                    maxcnt = 0
                    for topword in topics:
                        freofword= counter[topword]
                        if freofword> maxcnt:
                            maxcnt = freofword
                            mainTopic = topword
                for node in group:
                    indexOfmainTopic = features.index(mainTopic)
                    if g.has_edge(indexOfmainTopic,node):
                        GDlist.append((features[node], mainTopic))



            for clique in cliqueList:

                if len(clique) > 2:
                    relatedTerms = sorted_frequency_dict(clique,counter,features)

                    counter1 = 0
                    for t1,fr1 in relatedTerms.items():
                        counter1 = counter1+1
                        counter2 = 0
                        for t2,fr2 in relatedTerms.items():
                            counter2 = counter2 + 1
                            if counter1 == 1 and counter2 == 2:
                                meaningfulDiff = fr1 - fr2
                                freqSecondTerm = fr2
                                secondTerm = t2
                                firstTerm = t1
                                #print(meaningfulDiff)
                            if t1 == t2:
                                continue
                            if mat[features.index(t1)][features.index(t2)] > 0.81:

                                GDlist.extend([(t1,t2),(t2,t1)])
                            elif counter2 > 2 and freqSecondTerm - fr2 > meaningfulDiff:

                                GDlist.append((t2,secondTerm))
                                GDlist.append((secondTerm, firstTerm))
                            else:
                                if t2 != firstTerm:
                                    GDlist.append((t2,firstTerm))
    #print(labels)

    return  GDlist





def farthestNodes(grp,mat,features,counter):
    """
    takes a group of indeces of the terms from features list as an input
    and returns a pair of terms that are semantically the fartherst.
    If all the terms are semantically similar, it returns the most common term as a representer.

    :param grp: a list of indeces of the terms from features list that form a group
    :return: list of term(s) - the list has one or two members
    """
    min = 2.0
    lst = []
    for i in grp:
        for j in grp:
            sim = round(mat[i][j],2)
            #print(sim)
            if sim < min:
                min = sim
                tp = (i,j)
    term1 = features[tp[0]]
    term2 = features[tp[1]]
    lst.append(term1)
    lst.append(term2)

    if min > 0.40:
        lst = []
        countterm1 = counter[term1]
        countterm2 = counter[term2]
        if (countterm1 > countterm2):
            lst.append(term1)
        else:
            lst.append(term2)
    return lst


#visulaization

#
#sorted(zip(count, name), reverse=True)[:3]
# plot the communities
def plot_semanticGraph(finalListOfLabels,features,g):
    importantNodes = []
    for term in finalListOfLabels:
        importantNodes.append(features.index(term))

    color_map = []
    for node in g:
        if node in importantNodes:
            color_map.append('green')

        else:
            color_map.append('yellow')


    nx.draw(g, node_color=color_map, with_labels=True)
    plt.show()


def plot_semanticPrunedGraph(finalListOfLabels,features,g):

    mapping = {i:features[i] for i in list(g.nodes)}

    importantNodes = []
    for term in finalListOfLabels:
        importantNodes.append(features.index(term))
    #nonleading nodes will be removed
    # e = [x for x in list(g.nodes) if x not in importantNodes]
    # g.remove_nodes_from(e)

    H = nx.relabel_nodes(g, mapping)
    color_map = []
    for node in H:
        if node in finalListOfLabels:
            color_map.append('green')

        else:
            color_map.append('yellow')

    nx.draw(H, node_color=color_map, with_labels=True)
    plt.show()
#plot_semanticPrunedGraph(finalListOfLabels,features,g)
'''
# plot the communities
color_map = []
for node in g:
    if node in connectedGraph3NodesPlus[0]:
        color_map.append('blue')
    elif node in connectedGraph3NodesPlus[1]:
        color_map.append('green')
    elif node in connectedGraph3NodesPlus[2]:
        color_map.append('red')
    else:
        color_map.append('yellow')


nx.draw(g, node_color=color_map, with_labels=True)
plt.show()
'''


