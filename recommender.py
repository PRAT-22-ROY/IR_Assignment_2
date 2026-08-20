import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

class RecommenderSystem:
    def __init__(self, tfidf_matrix, df, metadata_df=None):
        self.tfidf_matrix = tfidf_matrix
        self.df = df.copy()
        self.meta_df = metadata_df.copy() if metadata_df is not None else None

    def get_content_based_recommendations(self, target_doc_index, top_k=5):
        if target_doc_index >= self.tfidf_matrix.shape[0] or target_doc_index < 0:
            return pd.DataFrame()

        target_vec = self.tfidf_matrix[target_doc_index]
        similarities = cosine_similarity(target_vec, self.tfidf_matrix).flatten()
        similar_indices = similarities.argsort()[-(top_k + 1):][::-1]
        
        recs = []
        for idx in similar_indices:
            if idx == target_doc_index:
                continue
                
            if similarities[idx] > 0:
                doc_id = self.df.iloc[idx]['Doc_ID']
                title = doc_id
                url = "#"
                category = "General"
                if self.meta_df is not None:
                    m = self.meta_df[self.meta_df['Doc_ID'] == doc_id]
                    if not m.empty:
                        title = m['Title'].values[0]
                        url = m['URL'].values[0]
                        category = m.get('Category', pd.Series(['General'])).values[0]
                        
                recs.append({
                    "Doc_ID": doc_id,
                    "Title": title,
                    "Category": category,
                    "Similarity_Score": round(float(similarities[idx]), 4),
                    "Content_Snippet": str(self.df.iloc[idx]['Content'])[:160] + "...",
                    "URL": url
                })
            if len(recs) == top_k:
                break
                
        return pd.DataFrame(recs)

    def get_hybrid_recommendations(self, target_doc_index, top_k=5, cat_boost=0.25):
        """Combines TF-IDF content similarity with category affinity weighting."""
        if target_doc_index >= self.tfidf_matrix.shape[0] or target_doc_index < 0:
            return pd.DataFrame()

        target_vec = self.tfidf_matrix[target_doc_index]
        text_sims = cosine_similarity(target_vec, self.tfidf_matrix).flatten()
        
        target_doc_id = self.df.iloc[target_doc_index]['Doc_ID']
        target_cat = ""
        if self.meta_df is not None:
            m = self.meta_df[self.meta_df['Doc_ID'] == target_doc_id]
            if not m.empty:
                target_cat = m.get('Category', pd.Series([''])).values[0]

        hybrid_scores = []
        for idx in range(len(text_sims)):
            if idx == target_doc_index:
                continue
            doc_id = self.df.iloc[idx]['Doc_ID']
            cat = ""
            if self.meta_df is not None:
                m = self.meta_df[self.meta_df['Doc_ID'] == doc_id]
                if not m.empty:
                    cat = m.get('Category', pd.Series([''])).values[0]
            
            # Boost score if category matches
            cat_match = 1.0 if (target_cat and cat and target_cat.lower() == cat.lower()) else 0.0
            final_sim = (1.0 - cat_boost) * text_sims[idx] + (cat_boost * cat_match)
            
            if final_sim > 0:
                title = doc_id
                url = "#"
                if self.meta_df is not None:
                    m = self.meta_df[self.meta_df['Doc_ID'] == doc_id]
                    if not m.empty:
                        title = m['Title'].values[0]
                        url = m['URL'].values[0]
                
                hybrid_scores.append({
                    "Doc_ID": doc_id,
                    "Title": title,
                    "Category": cat or "General",
                    "Text_Similarity": round(float(text_sims[idx]), 4),
                    "Category_Match": "Yes" if cat_match else "No",
                    "Hybrid_Score": round(float(final_sim), 4),
                    "Content_Snippet": str(self.df.iloc[idx]['Content'])[:150] + "...",
                    "URL": url
                })
                
        df_hyb = pd.DataFrame(hybrid_scores)
        if not df_hyb.empty:
            df_hyb = df_hyb.sort_values(by="Hybrid_Score", ascending=False).head(top_k)
        return df_hyb