import pandas as pd     
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv(r"C:\Users\Admin\OneDrive\Desktop\ml\sample_data_cleaning_project - Sample_data_cleaning_project.csv")
print(df.head())

# Data Information 
print(df.info())
print(df.describe())
print(df.columns)
print(df.shape)
print(df.dtypes)

# Handling Missing Values
print(df.isnull().sum())
mean = df['Age'].mean()
df['Age'] = df['Age'].fillna(mean)
mean1 = df['Salary'].mean()
df['Salary'] = df['Salary'].fillna(mean1)
print(df.isnull().sum())


# Handling Duplicates
print(df.duplicated().sum())
df.drop_duplicates(inplace=True)
print(df.duplicated().sum())

# Handling Outliers(IQR Method)
q1 = df['Salary'].quantile(0.25)
q3 = df['Salary'].quantile(0.75)

iqr = q3 - q1
lower_bound = q1 - 1.5 * iqr
upper_bound = q3 + 1.5 * iqr

print("Lower Bound:", lower_bound)
print("Upper Bound:", upper_bound)

outliers = df[(df['Salary'] < lower_bound) | (df['Salary'] > upper_bound)]
print("Outliers in Salary column:", outliers)
print("Total Outliers:", len(outliers))

# visualization of Outliers
plt.figure(figsize=(8,4))
sns.boxplot(x=df['Salary'])
plt.title('Boxplot of Salary')
plt.show()

# remove outliers
df = df[(df['Salary'] >= lower_bound) & (df['Salary'] <= upper_bound)]
 
 
#  convert Data Types
df['Join_Date'] = pd.to_datetime(df['Join_Date'])
print(df.head(10))

# divide catagorical and numerical columns
categorical_columns = df.select_dtypes(include=['object']).columns
print("Categorical Columns:", categorical_columns)
numerical_columns = df.select_dtypes(include=['int64', 'float64']).columns
print("Numerical Columns", numerical_columns)

# label encoding
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
print(df['Department'].value_counts())
df['Department'] = le.fit_transform(df['Department'])
print(df['Department'].value_counts())

# Save the cleaned data to a new CSV file
df.to_csv(r"C:\Users\Admin\OneDrive\Desktop\ml\cleaned_data.csv", index=False)


# Visualization of Categorical Columns
# Department Distribution
Department_counts = df['Department'].value_counts()
plt.figure(figsize=(8,4))
plt.title('Distribution of Department')
sns.barplot(x=Department_counts.index,y=Department_counts.values)
plt.xlabel('Department')
plt.ylabel('Count')
plt.xticks(rotation=45)
plt.show()

for col in numerical_columns:
    plt.figure(figsize=(8,4))
    plt.title(f'Distribution of {col}')
    sns.histplot(df[col], kde=True)
   
    
for col in numerical_columns:
    plt.figure(figsize=(8,4))
    plt.title(f'Scatter Plot of {col}')
    sns.scatterplot(x=df.index, y=df[col])
    plt.show()