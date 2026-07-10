import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
#Loading Data
df = pd.read_csv('insurance.csv')
print(df)

#ExploratorY Data AnalYsis
print('\nNumber of rows and columns in the data set: ',df.shape)
df.head()
df.describe()

#Handling Missing Values if the output is 0 then it's clear
missing_values = df.isnull().sum()
print(missing_values)

#Features and Target
input_df=df.drop(columns="expenses")
Target_df=df.expenses

#Label Encoding
from sklearn.preprocessing import LabelEncoder
columns_to_encode=["sex","smoker",'region']
LE=LabelEncoder()
for col in columns_to_encode:
    encoded_data=LE.fit_transform(input_df[col])
    input_df[col]=encoded_data

#Scaling
from sklearn.preprocessing import MinMaxScaler
scaler=MinMaxScaler()
scaler.fit(df[["expenses"]])
scaled_data=scaler.transform(df[["expenses"]])
Target_df=scaled_data

#Train/Test Split
from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(input_df, Target_df, test_size=0.2, random_state=20)

#Model Training
regression=LinearRegression()
regression.fit(x_train,y_train)

#Prediction
Prediction_test=regression.predict(x_test)

from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error

#Calculating Mean Absolute Error
MeanValue = mean_absolute_error(y_test,Prediction_test, multioutput='uniform_average') # it can be raw_values
print('Mean Absolute Error Value is : ', MeanValue)


#Calculating Mean Squared Error
MeanSquaredValue = mean_squared_error(y_test,Prediction_test, multioutput='uniform_average') # it can be raw_values
print('Mean Squared Error Value is : ', MeanSquaredValue )


#Calculating Median Squared Error
MedianSquared = median_absolute_error(y_test,Prediction_test)
print('Median Squared Error Value is : ', MedianSquared )


#Inverse Transform
prediction_test_original = scaler.inverse_transform(Prediction_test)
prediction_test_original

print("trained data", x_train.shape)
print("tested data", x_test.shape)