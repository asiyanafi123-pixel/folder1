import pandas as pd
import numpy as np

df = pd.read_csv("winequality-red.csv", sep=None, engine="python")

print(df.head())

df.fillna(df.mean(numeric_only=True), inplace=True)

print("Missing values:")
print(df.isnull().sum())



import pandas as pd
import numpy as np

# Load the dataset
df = pd.read_csv("winequality-red.csv", sep=";")

# Question 1: (Load the dataset and handle any missing data by replacing null values with the mean value of the respective column.)
df = df.fillna(df.mean(numeric_only=True))

print("QUESTION 1: Dataset Information")
print("Shape of dataset:", df.shape)
print("Missing values:\n", df.isnull().sum())
print("\nFirst 5 rows:")
print(df.head())


# Question 2:Extract the following columns as vectors: alcohol,citric acid.
alcohol = df["alcohol"].to_numpy()
citric_acid = df["citric acid"].to_numpy()

print("\nQUESTION 2: Vectors")
print("Alcohol Vector:")
print(alcohol)

print("\nCitric Acid Vector:")
print(citric_acid)


# Question 3: Select two features (e.g., alcohol and density) from the dataset and calculate the covariance matrix using np.cov(X.T), where X is the feature matrix consisting of theselected columns.(Score
X = df[["alcohol", "density"]].to_numpy()

cov_matrix = np.cov(X.T)

print("\nQUESTION 3: Covariance Matrix")
print(cov_matrix)


# Question 4: Eigenvalue and Eigenvector 
eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)

# Sort eigenvalues in descending order
indices = np.argsort(eigenvalues)[::-1]

eigenvalues = eigenvalues[indices]
eigenvectors = eigenvectors[:, indices]

print("\nQUESTION 4: Eigen Decomposition")

print("Top 2 Eigenvalues:")
print(eigenvalues[:2])

print("\nCorresponding Eigenvectors:")
print(eigenvectors[:, :2])


# Question 5:Which wine quality is most common in the dataset? How can you interpret the distribution of wine quality scores? 
quality_counts = df["quality"].value_counts().sort_index()

print("\nQUESTION 5: Wine Quality Distribution")
print(quality_counts)

most_common_quality = df["quality"].mode()[0]

print("\nMost Common Wine Quality:", most_common_quality)

print("Number of wines with most common quality:",
      quality_counts[most_common_quality])

print("\nPercentage Distribution:")
print((quality_counts / len(df) * 100).round(2))
