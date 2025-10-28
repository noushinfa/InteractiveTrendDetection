#-*- coding: utf-8 -*-
#installation: python -m spacy download zh_core_web_lg
import spacy
import pandas as pd
import numpy as np
import collections
import os
import networkx as nx
import matplotlib.pyplot as plt


#reading data
def readExcelDatatoList(fileName='VerbData.xlsx', sheet_Name='A1', cols=[13,14]):
    """
    Reads data from excel or csv file and return it as an numpy list of entries (comments/reviews)

    :param fileName: string of the name of the file
    :param sheet_name: string of the name of the sheet_name
    :param cols: integer/string list indicating number/name of columns
    :return: numpy list of entries/reviews

    """

    lst = []
    for i in cols:
        xlscol = [i]
        excel_data_df = pd.read_excel(os.getcwd()+r'\\'+fileName, sheet_name=sheet_Name, usecols=xlscol). dropna()
        eachColumn = excel_data_df.iloc[:, 0].tolist()
        lst.extend(eachColumn)

    return lst

def readCSVDatatoList(fileName, cols, duplicateDrop = True):
    """
        Reads data from excel or csv file and return it as an numpy list of entries (comments/reviews)

        :param fileName: string of the name of the file
        :param cols: integer/string list indicating number/name of columns
        :return: numpy list of entries/reviews

        """
    lst = []
    for i in cols:
        xlscol = [i]
        if duplicateDrop == True:
            excel_data_df = pd.read_csv(os.getcwd() + r'\\' + fileName, usecols=xlscol,sep=';').drop_duplicates()#,sep=';'
        if duplicateDrop == False:
            excel_data_df = pd.read_csv(os.getcwd() + r'\\' + fileName, usecols=xlscol)


        eachColumn = excel_data_df.iloc[:, 0].tolist()
        lst.extend(eachColumn)

    return lst

def readCSVDatatoDataFrame(fileName, cols):
    labels_df = pd.read_csv(os.getcwd() + r'\\' + fileName, usecols=cols).dropna()  # , nrows = 100
    return labels_df

def loading_langugaemodel(language):
    """
            Reads data from excel or csv file and return it as an numpy list of entries (comments/reviews)

            :param language: string variable indicating the language of to the data
            :param numppy_list: numpy list of entries/reviews/data - the output of readExcelData() or readCSVData()
            :return: language model as spacy nlp

            """
    data = ''
    if language == 'zh':
        langmodel = "zh_core_web_lg"
        #separator = '。'
    elif language == 'en':
        langmodel = "en_core_web_md"
        #separator = '.'
    elif language == 'de':
        langmodel = "de_core_news_md"
        #separator = '.'
    elif language == 'fr':
        langmodel = "fr_core_news_md"
        #separator = '.'
    elif language == 'nl':
        langmodel = "nl_core_news_md"
    else:
        print(
            "The selected language is not supported. "
            "Currently label extraction is possible on Chinese, English, French and German data.")

    nlp = spacy.load(langmodel)
    nlp.max_length = 5000000

    return nlp

def noun_tokenizer(language, numppy_list,nlp):
    """
        Reads data from excel or csv file and return it as an numpy list of entries (comments/reviews)

        :param language: string variable indicating the language of to the data
        :param numppy_list: numpy list of entries/reviews/data - the output of readExcelData() or readCSVData()
        :return: data in tokens = taken from the language model i SpaCy

        """
    data = ''
    if language == 'zh':
        #langmodel = "zh_core_web_lg"
        separator = '。'
    elif language == 'en':
        #from spacy.lang.en.stop_words import STOP_WORDS
        #langmodel = "en_core_web_sm"
        separator = '.'
        stopwords_extension = ['technology']
    elif language == 'de':
        #langmodel = "de_core_news_sm"
        separator = '.'
        stopwords_extension = ['hab','nen','einfach','mal', 'nem']
    elif language == 'fr':
        # langmodel = "de_core_news_sm"
        separator = '.'
    elif language == 'nl':
        # langmodel = "de_core_news_sm"
        separator = '.'
    else:
        print(
            "The selected language is not supported. Currently label extraction is possible on Chinese, English, French and German data.")
    for sentence in numppy_list:

        data = str(data) + separator + str(sentence)

    all_stopwords = nlp.Defaults.stop_words
    stopwords = [i for i in all_stopwords]
    stopwords.extend(stopwords_extension)


    doc = nlp(data)
    tokens = []
    for token in doc:

        if (token and token.vector_norm):
            tokentext = token.text
            tokentext = tokentext.replace(".", "").lower()
            #print(tokentext)
            if (token.pos_ == 'NOUN') and (tokentext not in stopwords) and (len(tokentext) > 2):
                tokens.append(tokentext)
                #print('added')

    return tokens

def noun_adjective_tokenizer(language, numppy_list,nlp):
    """
        Reads data from excel or csv file and return it as an numpy list of entries (comments/reviews)

        :param language: string variable indicating the language of to the data
        :param numppy_list: numpy list of entries/reviews/data - the output of readExcelData() or readCSVData()
        :return: data in tokens = taken from the language model i SpaCy

        """
    data = ''
    if language == 'zh':
        #langmodel = "zh_core_web_lg"
        separator = '。'
    elif language == 'en':
        #from spacy.lang.en.stop_words import STOP_WORDS
        #langmodel = "en_core_web_sm"
        separator = '.'
    elif language == 'de':
        #langmodel = "de_core_news_sm"
        separator = '.'
    elif language == 'fr':
        # langmodel = "de_core_news_sm"
        separator = '.'
    elif language == 'nl':
        # langmodel = "de_core_news_sm"
        separator = '.'
    else:
        print(
            "The selected language is not supported. Currently label extraction is possible on Chinese, English, French and German data.")
    for sentence in numppy_list:

        data = str(data) + separator + str(sentence)
    #nlp = loading_langugaemodel(language,numppy_list)
    all_stopwords = nlp.Defaults.stop_words

    doc = nlp(data)
    tokens = []
    for token in doc:
        if  (token and token.vector_norm):
            tokentext = token.text
            if (token.pos_ == 'NOUN' or token.pos_ == 'ADJ') and (tokentext not in all_stopwords) and (len(tokentext) > 2):
                tokens.append(tokentext.lower())

    return tokens



def noun_verb_tokenizer(language, numppy_list,nlp):
    """
        Reads data from excel or csv file and return it as an numpy list of entries (comments/reviews)

        :param language: string variable indicating the language of to the data
        :param numppy_list: numpy list of entries/reviews/data - the output of readExcelData() or readCSVData()
        :return: data in tokens = taken from the language model i SpaCy

        """
    data = ''
    if language == 'zh':
        #langmodel = "zh_core_web_lg"
        separator = '。'
    elif language == 'en':
        #from spacy.lang.en.stop_words import STOP_WORDS
        #langmodel = "en_core_web_sm"
        separator = '.'
    elif language == 'de':
        #langmodel = "de_core_news_sm"
        separator = '.'
    elif language == 'fr':
        # langmodel = "de_core_news_sm"
        separator = '.'
    elif language == 'nl':
        # langmodel = "de_core_news_sm"
        separator = '.'
    else:
        print(
            "The selected language is not supported. Currently label extraction is possible on Chinese, English, French and German data.")
    for sentence in numppy_list:

        data = str(data) + separator + str(sentence)
    #nlp = loading_langugaemodel(language,numppy_list)
    all_stopwords = nlp.Defaults.stop_words

    doc = nlp(data)
    tokens = []
    for token in doc:
        token = token.replace(".","")
        if  (token and token.vector_norm):
            tokentext = token.text
            if (token.pos_ == 'NOUN' or token.pos_ == 'VERB') and (tokentext not in all_stopwords) and (len(tokentext) > 2):
                tokens.append(tokentext.lower())

    return tokens



def tokenizer(language, numppy_list,nlp):
    """
        Reads data from excel or csv file and return it as an numpy list of entries (comments/reviews)

        :param language: string variable indicating the language of to the data
        :param numppy_list: numpy list of entries/reviews/data - the output of readExcelData() or readCSVData()
        :return: data in tokens = taken from the language model i SpaCy

        """
    data = ''
    if language == 'zh':
        #langmodel = "zh_core_web_lg"
        separator = '。'
    elif language == 'en':
        #from spacy.lang.en.stop_words import STOP_WORDS
        #langmodel = "en_core_web_sm"
        separator = '.'
    elif language == 'de':
        #langmodel = "de_core_news_sm"
        separator = '.'
    elif language == 'fr':
        # langmodel = "de_core_news_sm"
        separator = '.'
    elif language == 'nl':
        # langmodel = "de_core_news_sm"
        separator = '.'
    else:
        print(
            "The selected language is not supported. Currently label extraction is possible on Chinese, English and German data.")
    for sentence in numppy_list:

        data = data + separator + sentence
    #nlp = loading_langugaemodel(language,numppy_list)
    all_stopwords = nlp.Defaults.stop_words


    doc = nlp(data)
    tokens = []
    for token in doc:
        if  (token and token.vector_norm):
            tokentext = token.text
            if (tokentext not in all_stopwords) and (len(tokentext) > 2):
                tokens.append(tokentext.lower())

    return tokens
