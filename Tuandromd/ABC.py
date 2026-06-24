# Author's Name: Ahmed Mohmaed Saeed Kamal ,implementation is in python 3
# Attribute-Biased Classifier(ABC)
# Editing date: 24/7/2023
######################################################################################################################################################################################



import numpy as np
from sklearn.neighbors import KNeighborsClassifier


# Z is the testing dataset dropped the class column and changed this variable to numpy datatype.
# BTC is the Benign Training CodeBook.
# MTC is the Malware Training CodeBook.

def abc(Z,BTC,MTC):
    
    #Db is the list contains the total numbers of mean square for the j Benign CodeVeector in the iteration i
    #Dm is the list contains the total numbers of mean square for the j Malicious CodeVeector in the iteration i
    Malicious = []
    Benign = []
    
    for i in range(len(Z)):
        
        ACb=0      # variable contains the number of Attributes that near to the Benign classes
        ACm=0      # variable contains the number of Attributes that near to the Malicious classes
        Db = np.square(np.sum((Z[i] - BTC), axis=0))/len(BTC)
        Dm = np.square(np.sum((Z[i] - MTC), axis=0))/len(MTC)
        for j in range(len(Z[0])):
            if Db[j]<Dm[j]:
                ACb+=1
            else:
                ACm+=1
                
        if(ACb > ACm):
            Malicious.append(0)
            Benign.append(1)
        if(ACb < ACm):
            Malicious.append(1)
            Benign.append(0)            
        elif(ACb == ACm):
            if(min(Db) < min(Dm)):
                Malicious.append(0)
                Benign.append(1)
            else:
                Malicious.append(1)
                Benign.append(0)
        
    return Malicious, Benign

#def predict_proba(Z,BTC,MTC):
#
#    predict_proba = []
#    
#    #finding the min distance between the test data & the benign and the malicious vector
#    #by using yhe ecludian distance.
    
#    for i in range(len(Z)):
#        distancesMalicious = np.sqrt(np.sum((MTC - Z[i])**2, axis=1))
#        distancesBenign = np.sqrt(np.sum((BTC - Z[i])**2, axis=1))
        
#        #sigmoid function
#
#        predict_proba.append(1/(1+np.exp(-(distancesMalicious.min()-distancesBenign.min()))))
#        
#    return predict_proba

def predict_proba(Zm,Zb,BTC,MTC,K):
    
    X_train = BTC.copy()
    for j in range(len(MTC)):
        X_train.append(MTC[j])
    
    y_train = []
    
    for k in range(len(BTC)):
        y_train.append(0)
    for k in range(len(MTC)):
        y_train.append(1)
    
    X_test = np.concatenate([Zb,Zm])
    X_test = X_test.tolist()
    from sklearn.neighbors import KNeighborsClassifier
    neigh = KNeighborsClassifier(n_neighbors=K)
    neigh.fit(X_train,y_train)
    y_pred_proba = neigh.predict_proba(X_test)[::,1]
    
    y_test = []
    for i in range(len(Zb)):
        y_test.append(0)      
    for i in range(len(Zm)):
        y_test.append(1)
    return y_test, y_pred_proba
    
    