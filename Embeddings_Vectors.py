import nltk
import string
import os

from sklearn.feature_extraction.text import TfidfVectorizer
from nltk.stem.porter import PorterStemmer
from nltk.stem.snowball import SnowballStemmer
from sklearn import preprocessing
import numpy as np

#Import packages
from gensim.models.doc2vec import Doc2Vec, TaggedDocument
from nltk.tokenize import word_tokenize
import Text_Preprocessing as tp
import  FeatureSelection as fs
import createDataset as dataset
import FCM_clustering as fcmclustering

from keras.layers import Dense,Conv2D,MaxPooling2D,UpSampling2D
from keras import Input, Model
from keras.datasets import mnist
import numpy as np
import matplotlib.pyplot as plt

from tensorflow import keras
from tensorflow.keras.preprocessing.text import Tokenizer
from keras_preprocessing.sequence import pad_sequences
from tensorflow.keras import Input, Model, optimizers
from tensorflow.keras.layers import Bidirectional, LSTM, Embedding, RepeatVector, Dense



def Autoencoder_2_Vec(sentences,num_words,maxlen ,embed_dim ,batch_size):

        tokenizer = Tokenizer(num_words=num_words, split=' ')
        tokenizer.fit_on_texts(sentences)
        seqs = tokenizer.texts_to_sequences(sentences)
        pad_seqs = pad_sequences(seqs, maxlen)

        encoder_inputs = Input(shape=(maxlen,), name='Encoder-Input')
        emb_layer = Embedding(num_words, embed_dim, input_length=maxlen, name='Body-Word-Embedding', mask_zero=False)
        x = emb_layer(encoder_inputs)
        state_h = Bidirectional(LSTM(128, activation='relu', name='Encoder-Last-LSTM'))(x)
        encoder_model = Model(inputs=encoder_inputs, outputs=state_h, name='Encoder-Model')
        seq2seq_encoder_out = encoder_model(encoder_inputs)

        decoded = RepeatVector(maxlen)(seq2seq_encoder_out)
        decoder_lstm = Bidirectional(LSTM(128, return_sequences=True, name='Decoder-LSTM-before'))
        decoder_lstm_output = decoder_lstm(decoded)
        decoder_dense = Dense(num_words, activation='softmax', name='Final-Output-Dense-before')
        decoder_outputs = decoder_dense(decoder_lstm_output)

        seq2seq_Model = Model(encoder_inputs, decoder_outputs)
        seq2seq_Model.compile(optimizer=optimizers.Nadam(learning_rate=0.001), loss='sparse_categorical_crossentropy')
        history = seq2seq_Model.fit(pad_seqs, np.expand_dims(pad_seqs, -1),
                                    batch_size=batch_size,
                                    epochs=10)

        vecs = encoder_model.predict(pad_seqs)
        return vecs





def Gensim_Doc2Vec(docs):
        # Tokenization of each document
        tokenized_doc = []

        for d in docs:
                tokenized_doc.append(tp.tokenize4Embedding(d.lower()))
        # Convert tokenized document into gensim formated tagged data
        tagged_data = [TaggedDocument(d, [i]) for i, d in enumerate(tokenized_doc)]
        ## Train doc2vec model
        model = Doc2Vec(tagged_data, vector_size=10, window=2, min_count=1, workers=4, epochs = 100)
        # Save trained doc2vec model
        model.save("test_doc2vec.model")
        ## Load saved doc2vec model
        model= Doc2Vec.load("test_doc2vec.model")


        allArrays = np.stack([np.array(model.dv[i]) for i in range(0,len(docs))])


        return allArrays



if __name__ == '__main__':

        ## Exapmple document (list of sentences)
        docs = ["I love data science",
                "I love coding in python",
                "I love building NLP tool",
                "This is a good phone",
                "This is a good TV",
                "This is a good laptop"]



        vecs_Gensim_Doc2Vecs = Gensim_Doc2Vec(docs)
        #print(Gensim_Doc2Vec(docs))


        #SETTINGS: AUTOENCODERS
        num_words = 2000 #total numebr of words
        maxlen = 30 #maximum length of a document
        embed_dim = 150 #128
        batch_size = 16 #512


        docs_internally_tokenized = [" ".join(tp.tokenize4Embedding(doc)) for doc in docs]
        sentences = docs_internally_tokenized
        vecs_Autoencoder = Autoencoder_2_Vec(sentences,num_words,maxlen ,embed_dim ,batch_size)
        print(vecs_Autoencoder)



