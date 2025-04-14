# =========================================================
# -*- coding: utf-8 -*-
# @Time : 2024/6/18 13:00
# @Author : Stefan Wang
# @Email: 787758413@qq.com
# @File : EC_embedding.py
# @Project : CLIP-Driven-Universal-Model-main
# =========================================================
import os
import clip
import torch
import pandas as pd
import numpy as np
from transformers import BertTokenizer, BertModel
def min_max(vector):
    min_val = torch.min(vector,dim=0).values
    max_val = torch.max(vector,dim=0).values
    return (vector-min_val)/(max_val-min_val)
excel_file = '~/Desktop/EC_Before_Test/matched_testName.csv'
df = pd.read_csv(excel_file)
tl_column = df['TL']
location_column = df['Location']
t_5category_column = df['T']
name = df['Name']
tumor_features = []
# device = "cuda" if torch.cuda.is_available() else "cpu"
device = "cpu"
for i in range(len(df)):
    tumor_feature = {
        'TL': tl_column[i],
        'Location': location_column[i],
        'T_5category': t_5category_column[i],
    }
    tumor_features.append(tumor_feature)
# print(tumor_features)
# tokenizer = BertTokenizer.from_pretrained('google/tinybert-latest')
# model = BertModel.from_pretrained('google/tinybert-latest')
model, preprocess = clip.load('ViT-B/32', device)
descriptions = [f"Tumor with TL: {feature['TL']}, Location: {feature['Location']}, T_5category: {feature['T_5category']}" for feature in tumor_features]
# print(descriptions)
text_inputs = torch.cat([clip.tokenize(description) for description in descriptions]).to(device)
# text_inputs = torch.cat([tokenizer(description) for description in descriptions]).to(device)
# print(text_inputs.shape)
with torch.no_grad():
    text_features = model.encode_text(text_inputs)
    # print(text_features.shape, text_features.dtype)
    # print(text_features[0:3])
    text_features = min_max(text_features)
    # print(text_features[0:3])
    # print(text_features.shape, text_features.dtype)
    result = dict(zip(df['Name'],text_features))
    torch.save(result, '~/Desktop/DAFT-plus/U-Mamba-main/data/txt_encoding_test.pth')
