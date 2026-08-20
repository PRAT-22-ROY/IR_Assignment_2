import numpy as np
import pandas as pd
import networkx as nx
from sklearn.metrics.pairwise import cosine_similarity

class SearchEngine:
    def __init__(self, vectorizer, tfidf_matrix, df, metadata_df=None):
        self.vectorizer = vectorizer
        self.tfidf_matrix = tfidf_matrix
        self.df = df.copy()
        self.meta_df = metadata_df.copy() if metadata_df is not None else None
        self.pagerank_scores = None
        self.graph = None
        
        # Build initial graph
        self.calculate_pagerank(similarity_threshold=0.08)

    def search(self, query, top_k=5):
        if not query.strip() or self.tfidf_matrix is None:
            return pd.DataFrame()
            
        query_vec = self.vectorizer.transform([query.lower()])
        similarities = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
        top_indices = similarities.argsort()[-top_k:][::-1]
        
        results = []
        for idx in top_indices:
            if similarities[idx] > 0:
                doc_id = self.df.iloc[idx]['Doc_ID']
                title = doc_id
                url = "#"
                category = "General"
                if self.meta_df is not None:
                    match = self.meta_df[self.meta_df['Doc_ID'] == doc_id]
                    if not match.empty:
                        title = match['Title'].values[0]
                        url = match['URL'].values[0]
                        category = match.get('Category', pd.Series(['General'])).values[0]
                
                results.append({
                    "Doc_ID": doc_id,
                    "Title": title,
                    "Category": category,
                    "Relevance_Score": round(float(similarities[idx]), 4),
                    "Content_Snippet": str(self.df.iloc[idx]['Content'])[:180] + "...",
                    "URL": url
                })
        return pd.DataFrame(results)

    def calculate_pagerank(self, similarity_threshold=0.08):
        doc_sims = cosine_similarity(self.tfidf_matrix)
        G = nx.Graph()
        n = doc_sims.shape[0]
        
        for i in range(n):
            G.add_node(i)
            
        for i in range(n):
            for j in range(i + 1, n):
                if doc_sims[i, j] >= similarity_threshold:
                    G.add_edge(i, j, weight=float(doc_sims[i, j]))
                    
        self.graph = G
        try:
            self.pagerank_scores = nx.pagerank(G, weight='weight', alpha=0.85, max_iter=200)
        except Exception:
            self.pagerank_scores = {i: 1.0 / n for i in range(n)}
            
        return G

    def intelligent_search(self, query, top_k=5, alpha=0.65):
        if self.pagerank_scores is None:
            self.calculate_pagerank()
            
        query_vec = self.vectorizer.transform([query.lower()])
        cosine_sims = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
        
        # Max-min scale PageRank to [0, 1] range to fairly combine with cosine similarity
        pr_values = np.array(list(self.pagerank_scores.values()))
        pr_min, pr_max = pr_values.min(), pr_values.max()
        norm_pr = {k: (v - pr_min) / (pr_max - pr_min + 1e-9) for k, v in self.pagerank_scores.items()}
        
        results = []
        for idx in range(len(cosine_sims)):
            if cosine_sims[idx] > 0:
                doc_id = self.df.iloc[idx]['Doc_ID']
                title = doc_id
                url = "#"
                if self.meta_df is not None:
                    m = self.meta_df[self.meta_df['Doc_ID'] == doc_id]
                    if not m.empty:
                        title = m['Title'].values[0]
                        url = m['URL'].values[0]
                        
                c_score = float(cosine_sims[idx])
                pr_score = float(norm_pr.get(idx, 0.0))
                hybrid_score = (alpha * c_score) + ((1.0 - alpha) * pr_score)
                
                results.append({
                    "Doc_ID": doc_id,
                    "Title": title,
                    "Cosine_Score": round(c_score, 4),
                    "PageRank_Score": round(pr_score, 4),
                    "Hybrid_Rank_Score": round(hybrid_score, 4),
                    "Snippet": str(self.df.iloc[idx]['Content'])[:150] + "...",
                    "URL": url
                })
                
        res_df = pd.DataFrame(results)
        if not res_df.empty:
            res_df = res_df.sort_values(by="Hybrid_Rank_Score", ascending=False).head(top_k)
        return res_df