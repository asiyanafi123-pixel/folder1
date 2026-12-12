
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler, MinMaxScaler

# Load dataset
df = pd.read_csv("Employee.csv")

# Display first 5 rows
print("First 5 Rows:")
print(df.head())






 #uestion 1: Data Exploration (2 Marks)
#(a) Explore the data, list unique values in each feature and find its length.
#(b) Perform statistical analysis and renaming of columns.
 
 # Dataset shape
print("\nDataset Shape:")
print(df.shape)

# Unique values in each column
print("\nUnique Values:")

for col in df.columns:
    print("\nColumn:", col)
    print(df[col].unique())
    print("Length:", df[col].nunique())

# Statistical analysis
print("\nStatistical Analysis:")
print(df.describe(include="all"))

# Rename column names into lowercase
df.columns = df.columns.str.strip().str.lower()

print("\nRenamed Columns:")
print(df.columns)




#2: Data Cleaning

#1. Find missing and inappropriate values.
#2. Remove duplicate rows.
#3. Find outliers.
#4. Replace age 0 with NaN.
#5. Treat null values using mean, median or mode.



# Find missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Replace inappropriate age value 0 with NaN
df['age'] = df['age'].replace(0, np.nan)

# Correct inconsistent company names
df['company'] = df['company'].replace({
    'Tata Consultancy Services': 'TCS',
    'Infosys Pvt Lmt': 'Infosys',
    'Congnizant': 'Cognizant'
})

# Correct place spelling
df['place'] = df['place'].replace({
    'Podicherry': 'Puducherry'
})

# Remove duplicate rows
print("\nDuplicate Rows:")
print(df.duplicated().sum())

df = df.drop_duplicates()

# Find outliers using IQR method
print("\nOutlier Detection:")

for col in ['age', 'salary']:

    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)

    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    outliers = df[
        (df[col] < lower) |
        (df[col] > upper)
    ]

    print(col, "Outliers:", len(outliers))
    print(outliers[col].tolist())

# Fill numerical missing values with median
df['age'] = df['age'].fillna(df['age'].median())

df['salary'] = df['salary'].fillna(df['salary'].median())

# Fill categorical missing values with mode
for col in ['company', 'place']:
    df[col] = df[col].fillna(df[col].mode()[0])

# Check missing values after cleaning
print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

print("\nCleaned Dataset:")
print(df.head())

# Save cleaned dataset
df.to_csv("cleaned_employee.csv", index=False)


#3: Data Analysis
#1. Filter employees with age greater than 40 and salary less than 5000.
#2. Plot the chart using Age and Salary.
#3. Count the number of people from each place and represent it visually.


# Filter age > 40 and salary < 5000

filtered_data = df[
    (df['age'] > 40) &
    (df['salary'] < 5000)
]

print("\nFiltered Data:")
print(filtered_data)

# Plot Age and Salary
plt.figure(figsize=(8, 5))

plt.scatter(filtered_data['age'], filtered_data['salary'])

plt.xlabel("Age")
plt.ylabel("Salary")
plt.title("Age vs Salary")

plt.show()


# Count people from each place
place_count = df['place'].value_counts()

print("\nPeople From Each Place:")
print(place_count)

# Plot bar chart
plt.figure(figsize=(9, 5))

place_count.plot(kind='bar')

plt.xlabel("Place")
plt.ylabel("Number of People")
plt.title("Number of Employees From Each Place")

plt.xticks(rotation=45)
plt.tight_layout()

plt.show()





#4: Data Encoding

# Convert Gender into categorical data
df['gender'] = df['gender'].astype(str)

# Apply One-Hot Encoding
encoded_data = pd.get_dummies(
    df,
    columns=['company', 'place', 'country', 'gender'],
    dtype=int
)

print("\nEncoded Dataset:")
print(encoded_data.head())

# Save encoded dataset
encoded_data.to_csv("encoded_employee.csv", index=False)



#5: Feature Scaling

# Standard Scaling
standard_scaler = StandardScaler()

standard_data = standard_scaler.fit_transform(encoded_data)

standard_df = pd.DataFrame(
    standard_data,
    columns=encoded_data.columns
)

print("\nStandard Scaled Data:")
print(standard_df.head())

# Save Standard Scaled Data
standard_df.to_csv("standard_scaled_employee.csv", index=False)


# MinMax Scaling
minmax_scaler = MinMaxScaler()

minmax_data = minmax_scaler.fit_transform(encoded_data)

minmax_df = pd.DataFrame(
    minmax_data,
    columns=encoded_data.columns
)

print("\nMinMax Scaled Data:")
print(minmax_df.head())

# Save MinMax Scaled Data
minmax_df.to_csv("minmax_scaled_employee.csv", index=False)


print("\nDATA PREPROCESSING COMPLETED SUCCESSFULLY!")
print("completed")
