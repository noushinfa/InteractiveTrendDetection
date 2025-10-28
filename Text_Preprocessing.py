import nltk
import string
import os

from sklearn.feature_extraction.text import TfidfVectorizer
from nltk.stem.porter import PorterStemmer
from nltk.stem.snowball import SnowballStemmer
from sklearn import preprocessing
import pandas as pd

#nltk.download('punkt')
#nltk.download('stopwords')
#
# def remove_stopwords(tokens):
#     # English stopword nltk
#     stopwords = nltk.corpus.stopwords.words('english')
#     # stopwords.append('newWord')
#     filtered_tokens = [i for i in tokens if i not in stopwords]
#     return filtered_tokens
#
# def tokenize(text):
#     text = text.lower()
#     tokens = nltk.RegexpTokenizer(r"\w+").tokenize(text)
#     tokens = remove_stopwords(tokens)
#     stems = []
#     stemmer = SnowballStemmer("english")
#     for item in tokens:
#         stems.append(stemmer.stem(item))#PorterStemmer()
#     return stems


def remove_stopwords(tokens):
    # English stopword nltk
    stopwords = nltk.corpus.stopwords.words('english')#english

    filename = "stop_words_english_countwordsfree.csv"
    df = pd.read_csv(os.getcwd() + r'\\' + filename, names=['stopwords']).drop_duplicates()
    mystopwords = df['stopwords'].tolist()

    stopwords.extend(mystopwords)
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

def tokenize4Embedding(text):
    text = text.lower()
    #tokens = nltk.RegexpTokenizer(r"\w+").tokenize(text)
    tokens = nltk.RegexpTokenizer(r'[a-zA-Z]{3,30}').tokenize(text)
    tokens = remove_stopwords(tokens)
    return tokens

def data_to_np_TFIDF_Vector_features_tuples_NoTransform(listOftuples):

    vectorizer  = TfidfVectorizer(tokenizer=tokenize, sublinear_tf=True)#, stop_words='english'
    contents = [entry[1] for entry in listOftuples]
    X = vectorizer.fit(contents)


    featurenames = vectorizer.get_feature_names()
    featurenames_dict = {}
    for i,v in enumerate(featurenames):
        featurenames_dict.update({i:v})
    #print(featurenames_dict)


    return [X.toarray(),featurenames_dict]




def data_to_np_TFIDF_Vector_features_tuples(listOftuples):

    vectorizer  = TfidfVectorizer(tokenizer=tokenize, sublinear_tf=True)#, stop_words='english'
    contents = [entry[1] for entry in listOftuples]
    X = vectorizer .fit_transform(contents)


    featurenames = vectorizer.get_feature_names()
    featurenames_dict = {}
    for i,v in enumerate(featurenames):
        featurenames_dict.update({i:v})
    #print(featurenames_dict)


    return [X.toarray(),featurenames_dict]


def get_TFIDF_Vector_features_vocabGiven(listOftuples,features):
    vectorizer = TfidfVectorizer(tokenizer=tokenize,vocabulary=features, sublinear_tf=True)  # , stop_words='english'
    contents = [entry[1] for entry in listOftuples]
    X = vectorizer.fit_transform(contents)

    featurenames = vectorizer.get_feature_names()
    featurenames_dict = {}
    for i, v in enumerate(featurenames):
        featurenames_dict.update({i: v})
    # print(featurenames_dict)

    return [X.toarray(), featurenames_dict]

def data_to_np_TFIDF_Vector_features(doc_colection):

    vectorizer  = TfidfVectorizer(tokenizer=tokenize, stop_words='english')#, stop_words='english'
    X = vectorizer .fit_transform(doc_colection.values())


    featurenames = vectorizer.get_feature_names()
    featurenames_dict = {}
    for i,v in enumerate(featurenames):
        featurenames_dict.update({i:v})
    #print(featurenames_dict)


    return [X.toarray(),featurenames_dict]


if __name__ == '__main__':
    doc_tokens = {
        0: "Football is a family of team sports that involve, to varying degrees, kicking a ball to score a goal",
        1: "There are a number of references to traditional, ancient, or prehistoric ball games played in many different parts of the world.",
        2: "By the end of the 19th century, distinct regional codes were already developing: Gaelic football, for example, deliberately incorporated the rules of local traditional football games in order to maintain their heritage.",
        3: "The earliest reference to a game of football involving players passing the ball and attempting to score past a goalkeeper was written in 1633 by David Wedderburn",
        4: "Medicine is the scienceand practice of caring for a patient, managing the diagnosis, prognosis, prevention, treatment, palliation of their injury or disease, and promoting their health",
        5: "Medicine has been practiced since prehistoric times, during most of which it was an art (an area of skill and knowledge) frequently having connections to the religious and philosophical beliefs of local culture.",
        6: "Medical availability and clinical practice varies across the world due to regional differences in culture and technology.",
        7: "Medications (Rx): what drugs the patient takes including prescribed, over-the-counter, and home remedies, as well as alternative and herbal medicines or remedies. Allergies are also recorded."}

    doc_colection = {}
    X = data_to_np_TFIDF_Vector_features(doc_tokens)
    print(X)

