import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import joblib 

df=pd.read_csv('feeds.csv')

LabelEncoder=LabelEncoder()
df['action']=LabelEncoder.fit_transform(df['action'])#data trandform into the numeric data.

x=df[['temperature','humidity']]
y=df[['action']]

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)

model=LogisticRegression()
model.fit(x_train,y_train)

joblib.dump(model,'ac_model.pkl')

print ("model trained and downloaded sucessfully")
