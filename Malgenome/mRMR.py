# Author's Name: Ahmed Mohmaed Saeed Kamal ,implementation is in python 3
# Maximum Relevance and Minimum Redundancy algorithms(fcq, fcd, miq, mid, frq, rfcq, rfrq, xgbrq)
# Editing date: 7/6/2023
######################################################################################################################################################################################

import pandas as pd
import numpy as np
from sklearn.feature_selection import f_regression, f_classif
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from rdc import rdc
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.inspection import permutation_importance
#import shap
from xgboost import XGBClassifier




# X is the features,
# y is the target values(0,1)(class)
# n is the number of the most important features
    
def fcq(X,y,n):
    
    selected = []
    not_selected = list(X.columns)
    score_list=[]
    
    F = pd.Series(f_classif(X, y)[0], index = X.columns)
    corr = pd.DataFrame(.00001, index = X.columns, columns = X.columns)
    
    for i in range(n):
        if i == 0:
            selected.append(F[F==F.max()].index[0])
            not_selected.remove(F[F==F.max()].index[0])
            score_list.append(F.max())
        else:
            #for j in range(len(selected)):
            corr.loc[not_selected, selected[i-1]] = X[not_selected].corrwith(X[selected[i-1]]).abs().clip(.00001)
                
            score = F.loc[not_selected] / corr.loc[not_selected, selected].mean(axis = 1).fillna(.00001)
            score_list.append(score.max())
            selected.append(score[score==score.max()].index[0])
            not_selected.remove((score[score==score.max()].index[0]))
        
    return selected, score_list

def fcd(X,y,n):   

    selected = []
    not_selected = list(X.columns)
    score_list=[]
    
    F = pd.Series(f_classif(X, y)[0], index = X.columns)
    corr = pd.DataFrame(.00001, index = X.columns, columns = X.columns)
    
    for i in range(n):
        if i == 0:
            selected.append(F[F==F.max()].index[0])
            not_selected.remove(F[F==F.max()].index[0])
            score_list.append(F.max())
        else:
            
            #for j in range(len(selected)):
            corr.loc[not_selected, selected[i-1]] = X[not_selected].corrwith(X[selected[i-1]]).abs().clip(.00001)
                
            score = F.loc[not_selected] - corr.loc[not_selected, selected].mean(axis = 1).fillna(.00001)
            score_list.append(score.max())
            selected.append(score[score==score.max()].index[0])
            not_selected.remove((score[score==score.max()].index[0]))
        
    return selected, score_list

def miq(X,y,n):

    selected = []
    not_selected = list(X.columns)
    score_list=[]

    mutual_info = mutual_info_classif(X, y)
    mutual_info_redandancy = pd.DataFrame(.00001, index = X.columns, columns = X.columns)
    mutual_info = pd.Series(mutual_info)
    mutual_info.index = X.columns
        
    for i in range(n):        
        if i == 0:
            selected.append(mutual_info[mutual_info==mutual_info.max()].index[0])
            not_selected.remove(mutual_info[mutual_info==mutual_info.max()].index[0])
            score_list.append(mutual_info.max())
        else:            
            # j in range(len(selected)):
            v = mutual_info_regression(X[not_selected],X[selected[i-1]])
            v = pd.Series(v)
            v.index = X[not_selected].columns
            mutual_info_redandancy.loc[not_selected, selected[i-1]] = v.abs().clip(0.000001)
            
                #if j == (len(selected)-1):
            score = mutual_info.loc[not_selected] / mutual_info_redandancy.loc[not_selected, selected].mean(axis = 1).fillna(.00001)
            score_list.append(score.max())
            selected.append(score[score==score.max()].index[0])
            not_selected.remove((score[score==score.max()].index[0]))
            
    return selected, score_list
    
def mid(X,y,n):

    selected = []
    not_selected = list(X.columns)
    score_list=[]
    
    mutual_info = mutual_info_classif(X, y)
    mutual_info_redandancy = pd.DataFrame(.00001, index = X.columns, columns = X.columns)
    mutual_info = pd.Series(mutual_info)
    mutual_info.index = X.columns
        
    for i in range(n):
        if i == 0:
            selected.append(mutual_info[mutual_info==mutual_info.max()].index[0])
            not_selected.remove(mutual_info[mutual_info==mutual_info.max()].index[0])
            score_list.append(mutual_info.max())
        else:
            
            #for j in range(len(selected)):
            v = mutual_info_regression(X[not_selected],X[selected[i-1]])
            v = pd.Series(v)
            v.index = X[not_selected].columns
            mutual_info_redandancy.loc[not_selected, selected[i-1]] = v.abs().clip(0.000001)
            
                #if j == (len(selected)-1):
            score = mutual_info.loc[not_selected] - mutual_info_redandancy.loc[not_selected, selected].mean(axis = 1).fillna(.00001)
            score_list.append(score.max())
            selected.append(score[score==score.max()].index[0])
            not_selected.remove((score[score==score.max()].index[0]))
   
    return selected, score_list
    
def frq(X,y,n):

    selected = []
    not_selected = list(X.columns)
    score_list=[]
    
    F = pd.Series(f_classif(X, y)[0], index = X.columns)
    rdc1 = pd.DataFrame(.00001, index = X.columns, columns = X.columns)
        
    for i in range(n):
        if i == 0:
            selected.append(F[F==F.max()].index[0])
            not_selected.remove(F[F==F.max()].index[0])
            score_list.append(F.max())
        else:
            #for j in range(len(selected)):
            for l in range(len(not_selected)):
                rdc1.loc[not_selected[l], selected[i-1]] = rdc(X[not_selected[l]].to_numpy(),X[selected[i-1]].to_numpy()).clip(.00001)
                
            score = F.loc[not_selected] / rdc1.loc[not_selected, selected].mean(axis = 1).fillna(.00001)
            score_list.append(score.max())
            selected.append(score[score==score.max()].index[0])
            not_selected.remove((score[score==score.max()].index[0]))
    
    return selected, score_list
        
def rfcq(X,y,n):

    selected = []
    not_selected = list(X.columns)
    score_list=[]
    
    rf = RandomForestClassifier(n_estimators=100)
    rf = rf.fit(X,y)
    rf = pd.Series(rf.feature_importances_)
    rf.index = X.columns
    corr = pd.DataFrame(.00001, index = X.columns, columns = X.columns)

    for i in range(n):
        if i == 0:
            selected.append(rf[rf==rf.max()].index[0])
            not_selected.remove(rf[rf==rf.max()].index[0])
            score_list.append(rf.max())
        else:
            #for j in range(len(selected)):
            corr.loc[not_selected, selected[i-1]] = X[not_selected].corrwith(X[selected[i-1]]).abs().clip(.00001)
                
            score = rf.loc[not_selected] / corr.loc[not_selected, selected].mean(axis=1).fillna(.00001)
            score_list.append(score.max())
            selected.append(score[score==score.max()].index[0])
            not_selected.remove((score[score==score.max()].index[0]))     
        
    return selected, score_list
    

def rfrq(X,y,n):
    
    selected = []
    not_selected = list(X.columns)
    score_list=[]
    
    rf = RandomForestClassifier(n_estimators=100)
    rf = rf.fit(X,y)
    rf = pd.Series(rf.feature_importances_)
    rf.index = X.columns
    rdc1 = pd.DataFrame(.00001, index = X.columns, columns = X.columns)
        
    for i in range(n):
        if i == 0:
            selected.append(rf[rf==rf.max()].index[0])
            not_selected.remove(rf[rf==rf.max()].index[0])
            score_list.append(rf.max())
        else:
            #for j in range(len(selected)):
            for l in range(len(not_selected)):
                rdc1.loc[not_selected[l], selected[i-1]] = rdc(X[not_selected[l]].to_numpy(),X[selected[i-1]].to_numpy()).clip(.00001)
        
            score = rf.loc[not_selected] / rdc1.loc[not_selected, selected].mean(axis = 1).fillna(.00001)                    
            score_list.append(score.max())
            selected.append(score[score==score.max()].index[0])
            not_selected.remove((score[score==score.max()].index[0]))
                
    return selected, score_list
    
def xgbrq(X,y,n):
    
    selected = []
    not_selected = list(X.columns)
    score_list=[]
    
    xgbc = XGBClassifier()
    xgbc.fit(X,y)
    xgbc = pd.Series(xgbc.feature_importances_)
    xgbc.index = X.columns
    rdc1 = pd.DataFrame(.00001, index = X.columns, columns = X.columns)

    for i in range(n):
        if i == 0:
            selected.append(xgbc[xgbc==xgbc.max()].index[0])
            not_selected.remove(xgbc[xgbc==xgbc.max()].index[0])
            score_list.append(xgbc.max())
        else:
            
            #for j in range(len(selected)):
            for l in range(len(not_selected)):
                rdc1.loc[not_selected[l], selected[i-1]] = rdc(X[not_selected[l]].to_numpy(),X[selected[i-1]].to_numpy()).clip(.00001)
        
            score = xgbc.loc[not_selected] / rdc1.loc[not_selected, selected].mean(axis = 1).fillna(.00001)                    
            score_list.append(score.max())
            selected.append(score[score==score.max()].index[0])
            not_selected.remove((score[score==score.max()].index[0]))
                
    return selected, score_list