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


if __name__ == '__main__':


    langmodel = "en_core_web_lg"
    nlp = spacy.load(langmodel)

    term1 = "material"
    term2 = "fabric"

    print(similarity_func(term1, term2,nlp))

    myClaim = "\nA biocompatible hydrogel comprising sulfide, sulfone, a carbohydrate present in concentration from about 1 to about 99 wt% or sulfoxide copolymerized with a hydrophilic or hydrophobic copolymerizing material selected from the group consisting of an acrylamide, methacrylamide, acrylate, methacrylate, siloxane, vinyl and a derivative thereof present in concentration from about 1 to about 99 wt%.\n\n2 \nThe hydrogel of claim 1 wherein the sulfide is\n    \n\n3 \nThe hydrogel of claim 1 wherein the sulfone is\n    \n\n4 \nThe hydrogel of claim 1 wherein the carbohydrate is selected from the group consisting of compounds N-methyl-N-β-rhamnosyl acrylamide; N-[3-(2-N\u0027-ethyl propenamido)thiopropyl]-β-N-xylosyl acetamide; N-acryloyl-D-glucamine; N-acryloyl-N-methyl-D-glucamine; and N-acryloyl-N(4(3,6,9-trioxa)decyloxybenzyl)-D-glucamine.\n\n5 \nThe hydrogel of claim 1 wherein the sulfoxide is\n    \n\n6 \nThe hydrogel of claim 1 wherein the copolymerizing material is the derivative N-vinyl-pyrrolidone, hydroxyethyl methacrylate, methyl methacrylate, methacrylic acid, glycerol methacrylate, 1,2-dihydroxypropyl methacrylate or N,N,dimethyl acrylamide.\n\n7 \nThe hydrogel of claim 6 wherein the copolymerizing material is hydroxyethyl methacrylate sulfide present in concentration from about 1 to about 99 wt%, optionally from about 5 to about 40 wt%.\n\n8 \nThe hydrogel of claim 6 wherein the copolymerizing material is hydroxyethyl methacrylate sulfone present in concentration from about 1 to about 99 wt%, optionally from about 5 to about 40 wt%.\n\n9 \nThe hydrogel of claim 6 wherein the carbohydrate is present in concentration from about 5 to about 40 wt% and the copolymerizing material is 2-hydroxyethyl methacrylate present in concentration from about 60 to about 95 wt%.\n\n10 \nThe hydrogel of claim 6 wherein the copolymerizing material is hydroxyethyl methacrylate copolymerized with sulfoxide present in concentration from about 1 to about 99 wt%, optionally from about 5 to about 40 wt%.\n\n11 \nA soft contact lens fabricated from a hydrogel of any one of claims 1 to 5 wherein, if the hydrogel comprises a carbohydrate, the carbohydrate is present in concentration from about 5 to 40 wt% and the hydrophilic or hydrophobic coploymerizing material is present in concentration from about 60 to about 95 wt%.\n\n12 \nThe lens of claim 11 wherein the carbohydrate is present in concentration from about 10 to 20 wt%.\n\n13 \nThe lens of claim 11 wherein the hydrogel comprises from about 10 to about 40 wt% of sulfoxide.\n\n14 \nA biocompatable implant material for fabrication of implants or contact lenses, said material comprising from about 5 to about 50 wt% of a carbohydrate selected from the group of compounds consisting of compounds N-methyl-N-β-rhamnosyl acrylamide, N-[3-(2-N\u0027-ethyl propenamido)thiopropyl]-β-N-xylosyl acetamide, N-acryloyl-D-glucamine, N-acryloyl-N-methyl-D-glucamine, and N-acryloyl-N-(4(3,6,9-trioxa)decyloxybenzyl-D-glucamine, sulfoxide, sulfide or sulfone coploymerized with a hydrophilic or hydrophobic coploymerizing material selected from the group consisting of an acrylamide, methacrylamide, acrylate, methacrylate, siloxane, vinyl and a derivative thereof present in concentration from about 1 to about 99 wt%.\n\n15 \nThe material of claim 14 wherein the copolymerizing material is the derivative N-vinyl-pyrrolidone, hydroxyethyl methacrylate, methyl methacrylate, methacrylic acid, glycerol methacrylate, 1,2-dihydroxypropyl methacrylate or N,N,dimethyl acrylamide.\n\n16 \nA method for preparation of a biocompatible hydrogel comprising steps:\n  (a) preparing a sulfone, sulfide, carbohydrate or sulfoxide monomer; and  (b) copolymerizing said sulfone, sulfide, carbohydrate or sulfoxide with a hydrophilic or hydrophobic copolymerizing material selected from the group consisting of an acrylamide, methacrylamide, acrylate, methacrylate, siloxane, vinyl and a derivative thereof present in concentration from about 1 to about 99 wt% in the presence of water and ethylene glycol dimethacrylate.\n\n17 \nThe method of claim 16 wherein in step (b) a cross-linker and an inhibitor are additionally added.\n\n18 \nThe method of claim 17 wherein the copolymerizing material is N-vinyl-pyrrolidone, hydroxyethyl methacrylate, methyl methacrylate, methacrylic acid, glycerol methacrylate, 1,2-dihydroxypropyl methacrylate or N,N,dimethyl acrylamide.\n\n19 \nAn acrylamide-functionalized compound selected from the group consisting of methyl-3-(acryloyloxy)propyl sulfone, methyl-3-(acryloyloxy)propyl sulfide and methyl-3-(acryloyloxy)propyl sulfoxide.\n\n20 \nAn acrylamide-functionalized compound selected from the group consisting of N-methyl-N-β-rhamnosyl acrylamide, N-[3-(2-N\u0027-ethyl propenamido)thiopropyl]-β-N-xylosyl acetamide, N-acryloyl-D-glucamine, N-acryloyl-N-methyl-D-glucamine, and N-acryloyl-N-(4(3,6,9-trioxa)decyloxybenzyl-D-glucamine."
    print(len(myClaim.split(" ")))
    print(len(myClaim.split("\n")))
    print(len(myClaim.split(".")))



