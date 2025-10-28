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


def Json2DF(myfile):

    dataPerTerm = []
    data = json.load(myfile)

    for obj in data:
        #print(obj['fields']['PN'][0])
        temp_dict = {'PN': obj['fields']['PN'][0],
                     'CLMEN': obj['fields']['CLMEN'][0],
                     'TIEN': obj['fields']['TIEN'][0],
                     'AD': obj['fields']['AD'][0],
                     'DETD': obj['fields']['DETD'][0]
                     }
        dataPerTerm.append(temp_dict)

    df = pd.DataFrame(dataPerTerm).reset_index()
    return df

def database2allSnippets(df):
    df_snippets = pd.DataFrame()
    df_snippets = df.assign(CLMEN=df.CLMEN.str.split('.')).explode('CLMEN').reset_index(drop=True)
    return df_snippets


def my_snippets_dataframe(theme_terms,df_snippets):
    pattern = '|'.join(theme_terms)
    snippets_df = df_snippets.loc[(df_snippets['CLMEN']).str.lower().str.contains(pattern), ['PN','TIEN','CLMEN','AD']]

    snippets_df['AD'] = pd.to_datetime(snippets_df['AD'])
    snippets_df['AD'] = snippets_df['AD'].dt.date.astype('datetime64')

    return snippets_df

def refine_only_for_words(sentences):
    thisClaimSentences = []
    for sentence in sentences:
        sentence = sentence.replace("\n", "").replace("\t", "").replace("\\u", "").replace("-", " ").replace("(",
                                                                                                             " ").replace(
            ")", " ").replace("[", " ").replace("]", " ").replace("{", " ").replace("}", " ")
        sentence = re.sub(r'[^A-Za-z ]+', '', sentence)

        thisClaimSentences.append(sentence)
    return thisClaimSentences

def refine_words_and_digits(sentences):
    thisClaimSentences = []
    for sentence in sentences:
        sentence = sentence.replace("\n", "").replace("\t", "").replace("\\u", "").replace("-", " ").replace("(",
                                                                                                             " ").replace(
            ")", " ").replace("[", " ").replace("]", " ").replace("{", " ").replace("}", " ")

        sentence = re.sub(r'[^A-Za-z0-9 ]+', '', sentence)
        thisClaimSentences.append(sentence)
    return thisClaimSentences

def onlySearchTerm_index_Sentences (theme_terms,thisClaimSentences):
    thisClaim_onlySearchTerm_index_Sentences = [(i, sentence) for i, sentence in enumerate(thisClaimSentences) if any(" "+term+" " in sentence for term in theme_terms)]
    return thisClaim_onlySearchTerm_index_Sentences

def neighbouring_and_searchTerm_index_sentences(thisClaim_onlySearchTerm_indexes,thisClaimSentences):
    maxlen = len(thisClaimSentences)
    final_indexes = []
    for i in thisClaim_onlySearchTerm_indexes:
        before_index = i - 1
        after_index = i + 1
        if before_index > 0 and before_index not in final_indexes:
            final_indexes.append(before_index)
        if i not in final_indexes:
            final_indexes.append(i)
        if after_index < maxlen and after_index not in final_indexes:
            final_indexes.append(after_index)
    neighbouring_and_searchTerm_index_sentences_tupleList = [(i,thisClaimSentences[i]) for i in final_indexes]
    return neighbouring_and_searchTerm_index_sentences_tupleList

def PN_relevantExtracts_Claim_dict(theme_terms,fname):
    PN_relevantExtracts_dict = {}
    with open(fname, encoding="utf8") as myfile:
        df = Json2DF(myfile)
        print(df.shape)
        k = 0
        datalst = []
        for index, row in df.iterrows():
            thisClaim = row['CLMEN']
            PN = row["PN"]

            sentences = thisClaim.split(".")
            # column: claim
            thisClaimSentences = refine_only_for_words(sentences)

            # column: claim - only sentences with the search term
            thisClaim_onlySearchTerm_index_Sentences = onlySearchTerm_index_Sentences(theme_terms, thisClaimSentences)

            thisClaim_onlySearchTerm_Sentences = [element[1] for element in thisClaim_onlySearchTerm_index_Sentences]
            thisClaim_onlySearchTerm_Sentences = ". ".join(thisClaim_onlySearchTerm_Sentences)
            PN_relevantExtracts_dict.update({PN:thisClaim_onlySearchTerm_Sentences})


            #allClaims_senetnces_withsearchTerms.append(thisClaim_onlySearchTerm_Sentences)
            #thisClaim_onlySearchTerm_indexes = [element[0] for element in thisClaim_onlySearchTerm_index_Sentences]
        return  PN_relevantExtracts_dict

def PN_relevantExtracts_ClaimandDETD_dict(theme_terms,fname):
    PN_relevantExtracts_dict = {}
    with open(fname, encoding="utf8") as myfile:
        df = Json2DF(myfile)
        print(df.shape)

        allClaims_senetnces_withsearchTerms = []
        for index, row in df.iterrows():
            thisClaim = row['CLMEN']
            thisDETD = row['DETD']
            thisText = thisClaim+" "+thisDETD
            PN = row["PN"]

            sentences = thisText.split(".")
            # column: claim
            thisClaimSentences = refine_only_for_words(sentences)

            # column: claim - only sentences with the search term
            thisClaim_onlySearchTerm_index_Sentences = onlySearchTerm_index_Sentences(theme_terms, thisClaimSentences)

            thisClaim_onlySearchTerm_Sentences = [element[1] for element in thisClaim_onlySearchTerm_index_Sentences]
            thisClaim_onlySearchTerm_Sentences = ". ".join(thisClaim_onlySearchTerm_Sentences)
            PN_relevantExtracts_dict.update({PN:thisClaim_onlySearchTerm_Sentences})

            #allClaims_senetnces_withsearchTerms.append(thisClaim_onlySearchTerm_Sentences)
            #thisClaim_onlySearchTerm_indexes = [element[0] for element in thisClaim_onlySearchTerm_index_Sentences]
        return  PN_relevantExtracts_dict

def PN_ClaimandDETD_dict(fname):
    PN_relevantExtracts_dict = {}
    with open(fname, encoding="utf8") as myfile:
        df = Json2DF(myfile)
        print(df.shape)
        allClaims_senetnces_withsearchTerms = []
        for index, row in df.iterrows():
            thisClaim = row['CLMEN']
            thisDETD = row['DETD']
            thisText = thisClaim+" "+thisDETD
            PN = row["PN"]


            PN_relevantExtracts_dict.update({PN: thisText})


        return  PN_relevantExtracts_dict


def PN_Claim_dict(fname):
    PN_relevantExtracts_dict = {}
    with open(fname, encoding="utf8") as myfile:
        df = Json2DF(myfile)
        print(df.shape)
        for index, row in df.iterrows():
            thisClaim = row['CLMEN']

            thisText = thisClaim
            PN = row["PN"]

            PN_relevantExtracts_dict.update({PN: thisText})


        return  PN_relevantExtracts_dict


def df_PN_AD_DETDCLM_relevantExtracts(theme_terms,fname):
    PN_relevantExtracts_lst = []
    with open(fname, encoding="utf8") as myfile:
        df = Json2DF(myfile)
        print(df.shape)

        allClaims_senetnces_withsearchTerms = []
        for index, row in df.iterrows():
            thisClaim = row['CLMEN']
            thisDETD = row['DETD']
            thisAD = row['AD']
            thisText = thisClaim+" "+thisDETD
            thisPN = row["PN"]

            sentences = thisText.split(".")
            # column: claim
            thisClaimSentences = refine_only_for_words(sentences)

            # column: claim - only sentences with the search term
            thisClaim_onlySearchTerm_index_Sentences = onlySearchTerm_index_Sentences(theme_terms, thisClaimSentences)

            thisClaim_onlySearchTerm_Sentences = [element[1] for element in thisClaim_onlySearchTerm_index_Sentences]
            thisClaim_onlySearchTerm_Sentences = ". ".join(thisClaim_onlySearchTerm_Sentences)
            PN_relevantExtracts_lst.append((thisPN,thisAD,thisClaim_onlySearchTerm_Sentences))
        df_new = pd.DataFrame(PN_relevantExtracts_lst, columns=['PN', 'AD', 'DETDCLM'])

        return  df_new



def df_PN_AD_DETDCLM(fname):
    PN_relevantExtracts_lst = []
    with open(fname, encoding="utf8") as myfile:
        df = Json2DF(myfile)
        print(df.shape)

        allClaims_senetnces_withsearchTerms = []
        for index, row in df.iterrows():
            thisClaim = row['CLMEN']
            thisDETD = row['DETD']
            thisAD = row['AD']
            thisText = thisClaim+" "+thisDETD
            thisPN = row["PN"]

            PN_relevantExtracts_lst.append((thisPN,thisAD,thisText))

        df_new = pd.DataFrame(PN_relevantExtracts_lst, columns=['PN', 'AD', 'DETDCLM'])

        return  df_new






#feature numbers (Reuters and Patents)

def PN_fulltext_dict(fname,n):
    PN_relevantExtracts_dict = {}
    with open(fname, encoding="utf8") as myfile:
        df = Json2DF(myfile)
        #print(df.shape)
        allClaims_senetnces_withsearchTerms = []
        datalst = []
        for index, row in df.iterrows():
            thisTitle = row['TIEN']
            thisClaim = row['CLMEN']
            thisDETD = row['DETD']
            fulltext = thisTitle+" "+thisClaim+" "+thisDETD
            PN = row["PN"]
            dict4df = {
                "PN": PN,
                "fulltext":fulltext
            }

            datalst.append(dict4df)
        mydf = pd.DataFrame(datalst).reset_index()
        sliced_df = mydf.head(n)
        #print(sliced_df)



        return  sliced_df



if __name__ == '__main__':

    theme_terms= ["material","composed"]#["help","benefit"," usage "," use ","application"]
    fname = 'ContactlensesresultSet.dat'

    with open(fname, encoding="utf8") as myfile:
        df = Json2DF(myfile)
        print(df.shape)
        k = 0
        allClaims_senetnces_withsearchTerms = []
        for index, row in df.iterrows():
            thisClaim = row['CLMEN']
            #print('this claim: {}'.format(thisClaim))
            sentences = thisClaim.split(".")
            #column: claim
            thisClaimSentences = refine_only_for_words(sentences)


            #column: claim - only sentences with the search term
            thisClaim_onlySearchTerm_index_Sentences = onlySearchTerm_index_Sentences (theme_terms,thisClaimSentences)

            thisClaim_onlySearchTerm_Sentences = [element[1] for element in thisClaim_onlySearchTerm_index_Sentences]
            allClaims_senetnces_withsearchTerms.append(thisClaim_onlySearchTerm_Sentences)
            thisClaim_onlySearchTerm_indexes = [element[0] for element in thisClaim_onlySearchTerm_index_Sentences]
            #print("thisClaim_onlySearchTerm_Sentences: {}".format(thisClaim_onlySearchTerm_indexes))

            if len(thisClaim_onlySearchTerm_Sentences) == 0 :
                k = k+1
                #print('this claim: {}'.format(thisClaim))

            # column: claimn - sentences with search terms and their neighbouring sentences
            neighbouring_tupleList = neighbouring_and_searchTerm_index_sentences(thisClaim_onlySearchTerm_indexes, thisClaimSentences)

            final_indexes = [element[0] for element in neighbouring_tupleList]
            neighbouring_sentences = [element[1] for element in neighbouring_tupleList]
            #print("neighbouring sentences: {}".format(final_indexes))

            # column: claim - setentces with search terms and the setences with the key terms of those setnces directly with search term

        data = ''
        for claim in allClaims_senetnces_withsearchTerms:
            claim_ft = ". ".join(claim)
            data = data + claim_ft.lower()



        nlp = spacy.load("en_core_web_md")
        doc = nlp(data)

        # Tokenization
        tokens = []
        for token in doc:
            if token.pos_ == 'NOUN':
                tokens.append(token.text)

        counter = collections.Counter(tokens)
        print(counter)
        print(k)








