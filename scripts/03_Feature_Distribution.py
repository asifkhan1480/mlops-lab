import seaborn as sns
import matplotlib.pyplot as plt

import pandas as pd
df = pd.read_csv("data/raw/motor_dataset.csv")

#temperature and load distribution using histogram
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

sns.histplot(df["temperature"], kde=True, ax=axes[0])
axes[0].set_title("Temperature Distribution")

sns.histplot(df["load"], kde=True, ax=axes[1])
axes[1].set_title("Load Distribution")

plt.tight_layout()
plt.savefig("plots/histogram Temperature and Load distributions.png")



#Scatter plot showing relationship between current--->temperature and voltage----->load


fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Scatter plot 1 — current vs temperature
sns.scatterplot(
    data=df,
    x="current",
    y="temperature",
    ax=axes[0]
)
axes[0].set_title("Current vs Temperature")

# Scatter plot 2 — voltage vs load
sns.scatterplot(
    data=df,
    x="load",
    y="voltage",
    ax=axes[1]
)
axes[1].set_title("Load vs Voltage")

plt.tight_layout()
plt.savefig("plots/scatter_plots.png")

#Correlation Analysis
plt.figure(figsize=(10, 8))
correlation_matrix = df.corr(numeric_only=True)
sns.heatmap(
 correlation_matrix,
 annot=True,
 cmap="coolwarm"
)
plt.tight_layout()
plt.savefig("plots/correlation_matrix.png")


# Outliers

fig, axes = plt.subplots(1, 2, figsize=(12, 5))


sns.boxplot(
    data=df,
    y="temperature",
    ax=axes[0]
)
axes[0].set_title("Temperature Outliers")


sns.boxplot(
    data=df,
    y="current",
    ax=axes[1]
)
axes[1].set_title("Current Outliers")

plt.tight_layout()
plt.savefig("plots/outliers_temperature_current.png")


#Time series 

fig, axes = plt.subplots(
 2,
 1,
 figsize=(12, 10),
 sharex=True,
)
sns.lineplot(
 data=df,
 x="time_step",
 y="temperature",
 ax=axes[0],
)
axes[0].set_title("Temperature Over Time")
axes[0].set_ylabel("Temperature [°C]")
sns.lineplot(
 data=df,
 x="time_step",
 y="vibration",
 ax=axes[1],
)
axes[1].set_title("Vibration Over Time")
axes[1].set_ylabel("Vibration [mm/s]")
plt.tight_layout()
plt.savefig("plots/actual_data_over_time.png")


#pairplot

sns.pairplot(
 df,
 hue="fault_label"
)
plt.tight_layout()
plt.savefig("plots/pair_plot.png")


