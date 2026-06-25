import pandas as pd
df = pd.read_csv("data/raw/motor_dataset.csv")

#first few rows
print(df.head())

#dimensions
print(df.shape)
(1200, 12)

#column names
print(df.columns)


#Datatypes
print(df.dtypes)

#Statistical Properties
print(df.describe())

#Missing Values
print(df.isnull().sum())


#Class Distribution

print(df["fault_label"].value_counts())



