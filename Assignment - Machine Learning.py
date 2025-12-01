#!/usr/bin/env python
# coding: utf-8

# In[8]:


## Demonstrate k-means clustering

import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import confusion_matrix

#1. Load the data and name columns
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer/breast-cancer.data"

col_names = [
    "Class",
    "age", "menopause", "tumor-size", "inv-nodes",
    "node-caps", "deg-malig", "breast", "breast-quad", "irradiat"
]

df = pd.read_csv(url, header=None, names=col_names)

#2. Data cleaning
#Convert categorical variables to numeric
df_encoded = pd.get_dummies(df, drop_first=True)

#Extract X (everything except Class) and y (true labels)
X = df_encoded.drop("Class_recurrence-events", axis=1).values
y_true = df_encoded["Class_recurrence-events"].values

#Standardize
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

#3. K-means clustering
kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
kmeans.fit(X_scaled)

cluster_labels = kmeans.labels_

#4. Compare to true labels
cm = confusion_matrix(y_true, cluster_labels)
print("Confusion matrix:\n", cm)


# In[9]:


## Calculate the sum of least square error  

import matplotlib.pyplot as plt

#1. Compute SSE for different k

SSE = []
K_values = range(1, 11)    # k = 1 to 10

for k in K_values:
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=42)
    kmeans.fit(X_scaled)
    SSE.append(kmeans.inertia_)   # inertia_ = total within-cluster SSE

#2. Plot the Elbow Curve
plt.figure(figsize=(8, 5))
plt.plot(K_values, SSE, marker='o')
plt.xlabel("Number of clusters (k)")
plt.ylabel("Sum of Squared Errors (SSE)")
plt.title("Elbow Method for Optimal k")
plt.xticks(K_values)
plt.grid(True)
plt.show()

print("There is a large change from 1 to 2, a smaller change from 2 to 3, then generally diminishing drops after that. Therefore, the optimal value of k is likely 2")


# In[13]:


## Plot the optimal clusters

from sklearn.decomposition import PCA

#1. Fit K-means with optimal K = 2
kmeans = KMeans(n_clusters=2, n_init=10, random_state=42)
kmeans.fit(X_scaled)

labels = kmeans.labels_
centroids = kmeans.cluster_centers_

#2. Reduce dimensions to 2D for plotting using PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
centroids_pca = pca.transform(centroids)

#3. Plot clusters and centroids
plt.figure(figsize=(8,6))
plt.scatter(X_pca[:,0], X_pca[:,1], c=labels, cmap='viridis', alpha=0.6)
plt.scatter(centroids_pca[:,0], centroids_pca[:,1], marker='X', s=200, linewidths=2)
plt.title("K-means Clusters (k=2) with Centroids (PCA Projection)")
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")
plt.grid(True)
plt.show()

#These data are primarily categorical, but we've collapsed them to 2 dimensions using PCA and maintained as much variance as possible.
#Each point on the plot is a patient from the dataset, with the colors matching their cluster assignment and the X's the centroids.
#There is some overlap between these clusters, pointially due to all of the categorical data which may not be as amenable to k-means, but we still see
# general separation between groups.


# In[ ]:




