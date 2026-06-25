import pandas as pd
from sklearn.impute import SimpleImputer

df = pd.read_csv("data/raw/motor_dataset.csv")

#Missing values
print(df.isnull().sum())

#Missing Values Parcentage

missing_percentage = df.isnull().mean() * 100
print(missing_percentage)

#Handling missing values using SimpleImputer-"Median"
median_imputer = SimpleImputer(strategy="median")

df[["load", "voltage", "rpm"]] = median_imputer.fit_transform(
    df[["load", "voltage", "rpm"]]
)

#Handling missing values using SimpleImputer-"most_frequent"
most_freq_imputer = SimpleImputer(strategy="most_frequent")

df[["current", "power", "efficiency"]] = most_freq_imputer.fit_transform(
    df[["current", "power", "efficiency"]]
)


# Interpolate missing values for temperature, vibration, and pressure
df["temperature"] = df["temperature"].interpolate()
df["vibration"] = df["vibration"].interpolate()
df["pressure"] = df["pressure"].interpolate()


#Verify

print(df.isnull().sum())

# Handling Outliers using IQR
numeric_columns = [
    "time_step", "load", "rpm", "voltage", "current",
    "temperature", "vibration", "pressure", "power",
    "efficiency", "health_index"
]
df_clean = df.copy()
for col in numeric_columns:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]

    print(f"\n===== Outliers in {col} =====")
    print(outliers)

df_clean = df_clean[
        (df_clean[col] >= lower_bound) &
        (df_clean[col] <= upper_bound)
    ]

print("Outliers removed. New shape:", df_clean.shape)

df_clean.to_csv("data/processed/cleaned.csv", index=False)







