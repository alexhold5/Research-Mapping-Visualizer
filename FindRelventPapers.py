#!/usr/bin/env python
# coding: utf-8

# In[ ]:


from pathlib import Path
from zipfile import ZipFile
import pandas as pd

zip_path = Path(r"C:\Users\mythi\Downloads\archive (4).zip")
json_name = "arxiv-metadata-oai-snapshot.json"

with ZipFile(zip_path) as archive:
    with archive.open(json_name) as json_file:
        papers = pd.read_json(
            json_file, lines=True, nrows=287421, dtype={"id": str}
        )

papers = papers[["id", "title", "abstract"]].rename(
    columns={"id": "arxiv_id", "abstract": "summary"}
)

df = pd.read_csv(r"C:\\Users\\mythi\\Downloads\\enriched_arXiv_scientific_dataset.csv")

search_papers = (
    df.dropna(subset=["title", "summary", "x_2d", "y_2d", "influence_score"])
    .copy()
    .reset_index(drop=True)
)

search_papers.to_csv("arxiv_map_test_papers.csv", index=False)

#embeddings = get_embeddings(
   # "arxiv_map_test_papers.csv",
  #  "scibert_embeddings_map_test.npy",
#)

import numpy as np

embeddings = np.load("C:\\Users\\mythi\\Downloads\\scibert_embeddings.npy")

if embeddings.shape[0] != len(search_papers):
    raise ValueError("The number of embeddings must match the number of search papers.")


# In[6]:


import numpy as np
from sklearn.metrics.pairwise import cosine_distances

query_row = 0
query_paper = search_papers.iloc[query_row]
cluster_title = query_paper["cluster_title"]

if pd.isna(cluster_title):
    raise ValueError("The query paper has no cluster_title.")

# Find row positions in the same cluster and exclude the query paper.
same_cluster = search_papers["cluster_title"].eq(cluster_title).fillna(False)
candidate_rows = np.flatnonzero(same_cluster.to_numpy())
candidate_rows = candidate_rows[candidate_rows != query_row]

print("Query paper:", query_paper["title"])
print("Cluster:", cluster_title)

if len(candidate_rows) == 0:
    print("No other papers in this cluster were found in search_papers.")
else:
    cosine = cosine_distances(
        embeddings[[query_row]], embeddings[candidate_rows]
    )[0]

    coordinate_columns = ["x_2d", "y_2d"]
    query_xy = search_papers.iloc[[query_row]][coordinate_columns].to_numpy(dtype=float)
    candidate_xy = search_papers.iloc[candidate_rows][coordinate_columns].to_numpy(dtype=float)
    euclidean = np.linalg.norm(candidate_xy - query_xy, axis=1)

    closest = cosine.argsort()[:10]
    results = search_papers.iloc[candidate_rows[closest]][
        ["id", "title", "cluster_title"]
    ].copy()
    results["cosine_distance"] = cosine[closest]
    results["euclidean_distance"] = euclidean[closest]

    display(results)


# In[8]:


import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_distances


def find_top_3_papers(input_titles):
    if isinstance(input_titles, str):
        input_titles = [input_titles]

    input_titles = list(dict.fromkeys(input_titles))
    if not input_titles:
        raise ValueError("Enter at least one paper title.")

    query_rows = []
    for title in input_titles:
        matches = search_papers["title"].eq(title).fillna(False)
        rows = np.flatnonzero(matches.to_numpy())

        if len(rows) == 0:
            raise ValueError(f"Title not found in search_papers: {title!r}")
        if len(rows) > 1:
            raise ValueError(f"Multiple papers have this title: {title!r}")

        query_rows.append(rows[0])

    query_clusters = search_papers.iloc[query_rows]["cluster_title"]
    if query_clusters.isna().any() or query_clusters.nunique() != 1:
        raise ValueError("All input papers must share one cluster_title.")

    cluster = query_clusters.iloc[0]
    same_cluster = search_papers["cluster_title"].eq(cluster).fillna(False)
    candidate_rows = np.flatnonzero(same_cluster.to_numpy())
    candidate_rows = candidate_rows[~np.isin(candidate_rows, query_rows)]

    if len(candidate_rows) == 0:
        return pd.DataFrame(columns=[
            "title",
            "average_cosine_distance",
            "average_euclidean_distance",
        ])

    distances = cosine_distances(
        embeddings[query_rows],
        embeddings[candidate_rows],
    )
    average_distances = distances.mean(axis=0)

    top_3 = np.argsort(average_distances)[:3]
    top_rows = candidate_rows[top_3]
    results = search_papers.iloc[top_rows][["title"]].copy()
    results["average_cosine_distance"] = average_distances[top_3]

    coordinate_columns = ["x_2d", "y_2d"]
    query_xy = search_papers.iloc[query_rows][coordinate_columns].to_numpy(dtype=float)
    top_xy = search_papers.iloc[top_rows][coordinate_columns].to_numpy(dtype=float)

    differences = query_xy[:, None, :] - top_xy[None, :, :]
    euclidean_distances = np.linalg.norm(differences, axis=2)
    results["average_euclidean_distance"] = euclidean_distances.mean(axis=0)

    return results.reset_index(drop=True)


# In[10]:


def find_relevent_papers(input_titles):
    if isinstance(input_titles, str):
        input_titles = [input_titles]

    input_titles = list(dict.fromkeys(input_titles))
    if not input_titles:
        raise ValueError("Enter at least one paper title.")

    titles_by_cluster = {}

    for title in input_titles:
        matches = search_papers["title"].eq(title).fillna(False)
        clusters = search_papers.loc[matches, "cluster_title"]

        if clusters.empty:
            raise ValueError(f"Title not found in search_papers: {title!r}")
        if len(clusters) > 1:
            raise ValueError(f"Multiple papers have this title: {title!r}")

        cluster = clusters.iloc[0]
        if pd.isna(cluster):
            raise ValueError(f"Paper has no cluster_title: {title!r}")

        titles_by_cluster.setdefault(cluster, []).append(title)

    cluster_results = []
    for cluster, titles in titles_by_cluster.items():
        results = find_top_3_papers(titles)
        results.insert(0, "cluster_title", cluster)
        cluster_results.append(results)

    return pd.concat(cluster_results, ignore_index=True)


# In[ ]:





# In[20]:


from pathlib import Path

print("Notebook working folder:", Path.cwd())

for name in ["arxiv_map_test_papers.csv", "scibert_embeddings_map_test.npy"]:
    path = Path(name)
    print(f"{'Found' if path.is_file() else 'Missing'}: {path.resolve()}")


# In[ ]:




