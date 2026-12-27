import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as  sns
import warnings 
warnings.filterwarnings("ignore") #hide warnings 

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder,StandardScaler
from sklearn.linear_model import Perceptron
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix
from sklearn.datasets import load_iris

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense,Dropout
from tensorflow.keras.utils import to_categorical

iris=load_iris(as_frame=True)
df=iris.frame
df.columns=['SepalLengthCm','SepalWidthCm','PetalLengthCm','PetalWidthCm','Species']
df['Species']=df['Species'].map({0:'setosa',1:'versicolor',2:'virginica'})
print(df.head())
df.info()
sns.pairplot(df,hue='Species') #plot every pair of columns colored by species 
plt.show()

X = df.drop(columns=['Species'])
y = df['Species']

encoder = LabelEncoder()
y_int = encoder.fit_transform(y) #setosa -0 versicolor-1 virginica-2

X_train, X_test, y_train, y_test = train_test_split(
    X, y_int, test_size=0.2, random_state=42, stratify=y_int)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

per = Perceptron(max_iter=1000, random_state=42)
per.fit(X_train_scaled, y_train)

y_pred_percep = per.predict(X_test_scaled)
print(accuracy_score(y_test, y_pred_percep))
