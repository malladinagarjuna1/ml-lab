import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from collections import Counter
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

file_path = "/kaggle/input/bitcoin-updated/bitcoin (1).csv"   

df = pd.read_csv(file_path)
df.columns = ['source', 'target', 'rating', 'time']

print("Dataset Loaded:")
print(df.head())
print(df.shape)

G = nx.DiGraph()

for _, row in df.iterrows():
    G.add_edge(row['source'], row['target'], sign=row['rating'])

print(f"Graph Created ")
print(f"Nodes: {G.number_of_nodes()}")
print(f"Edges: {G.number_of_edges()}")

degrees = [d for n, d in G.degree()]
degree_counts = Counter(degrees)

x = sorted(degree_counts.keys())
y = [degree_counts[i] for i in x]

plt.figure(figsize=(10,6))
plt.bar(x, y)
plt.xscale("log")
plt.yscale("log")
plt.xlabel("Degree")
plt.ylabel("Number of Nodes")
plt.title("Degree Distribution (log-log)")
plt.show()


density = nx.density(G)
clustering_coeff = nx.transitivity(G.to_undirected())

print(f"Edge Density: {density:.6f}")
print(f"Global Clustering Coefficient: {clustering_coeff:.6f}")

def katz_similarity(G, u, v, beta=0.005, max_path_len=3):
    score = 0.0
    paths = {u: 1.0}
    for _ in range(max_path_len):
        new_paths = {}
        for node in paths:
            for nbr in G.neighbors(node):
                new_paths[nbr] = new_paths.get(nbr, 0) + paths[node]
        score += beta * new_paths.get(v, 0)
        paths = new_paths
    return score

Gu = G.to_undirected()
edges_sample = list(G.edges())[:5000]   # sample 5000 edges for speed
features = []

print("Computing Graph Features...")
for (u, v) in tqdm(edges_sample):

    # Common Neighbors
    try:
        cn = len(list(nx.common_neighbors(Gu, u, v)))
    except:
        cn = 0

    # Adamic-Adar Index
    try:
        aa = list(nx.adamic_adar_index(Gu, [(u, v)]))[0][2]
    except:
        aa = 0

    # Preferential Attachment
    try:
        pa = list(nx.preferential_attachment(Gu, [(u, v)]))[0][2]
    except:
        pa = 0

    # Katz Similarity
    try:
        katz = katz_similarity(Gu, u, v)
    except:
        katz = 0

    # Label: 1 (positive), 0 (negative)
    label = 1 if G[u][v]['sign'] == 1 else 0

    features.append([u, v, cn, aa, pa, katz, label])

features_df = pd.DataFrame(features,
                           columns=['u', 'v', 'CN', 'AA', 'PA', 'Katz', 'Label'])

print("Feature Sample:")
print(features_df.head())

features_df.to_csv("/kaggle/working/signed_features.csv", index=False)
print("CSV Saved → /kaggle/working/signed_features.csv")


X = features_df[['CN', 'AA', 'PA', 'Katz']]
y = features_df['Label']

X_train, X_test, y_train, y_test = train_test_split(X, y,
                                                    test_size=0.2,
                                                    random_state=42)

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)


macro_f1 = f1_score(y_test, y_pred, average='macro')
micro_f1 = f1_score(y_test, y_pred, average='micro')
weighted_f1 = f1_score(y_test, y_pred, average='weighted')

print("\n=== MODEL PERFORMANCE ===")
print(f"Macro F1 Score: {macro_f1:.4f}")
print(f"Micro F1 Score: {micro_f1:.4f}")
print(f"Weighted F1 Score: {weighted_f1:.4f}")