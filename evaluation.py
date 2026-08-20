import numpy as np
import pandas as pd

class IREvaluator:
    def __init__(self):
        pass

    def precision_at_k(self, relevant_docs, retrieved_docs, k):
        retrieved_k = retrieved_docs[:k]
        if k == 0:
            return 0.0
        return len([d for d in retrieved_k if d in relevant_docs]) / k

    def recall_at_k(self, relevant_docs, retrieved_docs, k):
        retrieved_k = retrieved_docs[:k]
        if not relevant_docs:
            return 0.0
        return len([d for d in retrieved_k if d in relevant_docs]) / len(relevant_docs)

    def f1_score(self, precision, recall):
        if (precision + recall) == 0:
            return 0.0
        return 2 * (precision * recall) / (precision + recall)

    def average_precision(self, relevant_docs, retrieved_docs):
        if not relevant_docs:
            return 0.0
        ap, rel_count = 0.0, 0
        for i, doc in enumerate(retrieved_docs):
            if doc in relevant_docs:
                rel_count += 1
                ap += rel_count / (i + 1)
        return ap / len(relevant_docs)

    def reciprocal_rank(self, relevant_docs, retrieved_docs):
        for i, doc in enumerate(retrieved_docs):
            if doc in relevant_docs:
                return 1.0 / (i + 1)
        return 0.0

    def dcg_at_k(self, relevant_docs, retrieved_docs, k):
        dcg = 0.0
        for i, doc in enumerate(retrieved_docs[:k]):
            rel = 1 if doc in relevant_docs else 0
            dcg += rel / np.log2(i + 2)
        return dcg

    def ndcg_at_k(self, relevant_docs, retrieved_docs, k):
        actual_dcg = self.dcg_at_k(relevant_docs, retrieved_docs, k)
        ideal_order = sorted(retrieved_docs, key=lambda x: 1 if x in relevant_docs else 0, reverse=True)
        ideal_dcg = self.dcg_at_k(relevant_docs, ideal_order, k)
        return actual_dcg / ideal_dcg if ideal_dcg > 0 else 0.0

    def evaluate_live_corpus(self, search_engine, metadata_df, k=5):
        """
        Dynamically derives queries from actual categories/titles in metadata and evaluates retrieval.
        """
        if metadata_df is None or 'Category' not in metadata_df.columns:
            return pd.DataFrame(), {"MAP": 0.0, "MRR": 0.0}

        categories = [c for c in metadata_df['Category'].unique() if c and c.lower() != 'general'][:4]
        if not categories:
            categories = ['business', 'tech', 'sport', 'politics']

        results_list = []
        map_total, mrr_total = 0.0, 0.0

        for cat in categories:
            # Ground truth: All documents belonging to this category
            relevant_docs = metadata_df[metadata_df['Category'].str.lower() == cat.lower()]['Doc_ID'].tolist()
            if not relevant_docs:
                continue

            query = cat
            search_res = search_engine.search(query, top_k=k * 2)
            retrieved_docs = search_res['Doc_ID'].tolist() if not search_res.empty else []

            p_k = self.precision_at_k(relevant_docs, retrieved_docs, k)
            r_k = self.recall_at_k(relevant_docs, retrieved_docs, k)
            f1 = self.f1_score(p_k, r_k)
            ap = self.average_precision(relevant_docs, retrieved_docs)
            rr = self.reciprocal_rank(relevant_docs, retrieved_docs)
            ndcg = self.ndcg_at_k(relevant_docs, retrieved_docs, k)

            map_total += ap
            mrr_total += rr

            results_list.append({
                "Query": f"Category: '{cat}'",
                f"Precision@{k}": round(p_k, 3),
                f"Recall@{k}": round(r_k, 3),
                "F1_Score": round(f1, 3),
                "Avg_Precision": round(ap, 3),
                "Reciprocal_Rank": round(rr, 3),
                f"NDCG@{k}": round(ndcg, 3)
            })

        n_q = len(results_list)
        summary = {
            "MAP": round(map_total / n_q, 4) if n_q > 0 else 0.0,
            "MRR": round(mrr_total / n_q, 4) if n_q > 0 else 0.0
        }
        return pd.DataFrame(results_list), summary