import os
import streamlit as st
import pandas as pd
import numpy as np

# Import backend modules
from data_ingestion import HybridDataIngestion
from text_mining import TextMiner
from search_ranking import SearchEngine
from recommender import RecommenderSystem
from evaluation import IREvaluator

st.set_page_config(
    page_title="IR Group 81 Assignment 2",
    page_icon="🔍",
    layout="wide"
)

# Custom Styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    
    .top-banner {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 50%, #2563EB 100%);
        color: white;
        padding: 22px 28px;
        border-radius: 12px;
        margin-bottom: 24px;
    }
    .top-banner h1 { margin: 0; font-size: 26px; font-weight: 700; color: #FFFFFF !important; }
    .top-banner p { margin: 6px 0 0 0; font-size: 14px; color: #93C5FD; }
    
    .stat-box {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 16px;
        text-align: center;
    }
    .stat-num { font-size: 24px; font-weight: 700; color: #1E3A8A; }
    .stat-label { font-size: 12px; color: #64748B; text-transform: uppercase; margin-top: 4px; }
    
    .doc-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #2563EB;
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 12px;
    }
    .doc-title { font-size: 16px; font-weight: 600; color: #1E293B; margin-bottom: 4px; }
    .doc-body { font-size: 14px; color: #334155; line-height: 1.5; margin-bottom: 8px; }
    .badge {
        display: inline-block;
        background: #EFF6FF;
        color: #1D4ED8;
        font-size: 11px;
        font-weight: 600;
        padding: 2px 8px;
        border-radius: 4px;
        margin-right: 6px;
    }
</style>
""", unsafe_allow_html=True)

# Top Banner Title
st.markdown("""
<div class="top-banner">
    <h1>IR Group 81 Assignment 2</h1>
    <p>End-to-End News Retrieval, Graph PageRank Ranking, and Hybrid Recommendation Engine</p>
</div>
""", unsafe_allow_html=True)

def load_stored_dataset():
    if os.path.exists("data/documents.csv") and os.path.exists("data/metadata.csv"):
        docs_df = pd.read_csv("data/documents.csv")
        meta_df = pd.read_csv("data/metadata.csv")
        return docs_df, meta_df
    return None, None

# Initialize Session State
if 'documents_df' not in st.session_state or st.session_state['documents_df'] is None:
    docs_init, meta_init = load_stored_dataset()
    if docs_init is not None:
        st.session_state['documents_df'] = docs_init
        st.session_state['metadata_df'] = meta_init
    else:
        st.session_state['documents_df'] = pd.DataFrame({
            "Doc_ID": ["DOC_0001", "DOC_0002", "DOC_0003"],
            "Content": [
                "Stock markets rally as tech and financial equities gain on strong economic data.",
                "Technical analysis and swing trading require strict risk management and chart indicators.",
                "Information retrieval systems use inverted indexes and PageRank algorithms for web search."
            ]
        })
        st.session_state['metadata_df'] = pd.DataFrame({
            "Doc_ID": ["DOC_0001", "DOC_0002", "DOC_0003"],
            "Title": ["Market Rally in Equities", "Technical Analysis in Trading", "Information Retrieval & Search"],
            "Category": ["Finance", "Finance", "Tech"],
            "Source": ["Seed Data", "Seed Data", "Seed Data"],
            "URL": ["https://example.com/1", "https://example.com/2", "https://example.com/3"],
            "Date_Scraped": ["2026-08-20 12:00:00"] * 3
        })

if 'miner' not in st.session_state or st.session_state['miner'] is None:
    miner = TextMiner(st.session_state['documents_df'], st.session_state['metadata_df'])
    tfidf_mat = miner.build_features(strategy='lemmatize')
    st.session_state['miner'] = miner
    st.session_state['tfidf_matrix'] = tfidf_mat
    st.session_state['search_engine'] = SearchEngine(miner.vectorizer, tfidf_mat, miner.df, st.session_state['metadata_df'])

# Sidebar Navigation
st.sidebar.markdown("### IR System Modules")
app_mode = st.sidebar.radio(
    "Select Panel:",
    [
        "Dashboard", 
        "Crawling & Ingestion", 
        "Index Management", 
        "Search Interface", 
        "Ranking Visualization", 
        "Recommendation Panel", 
        "Evaluation Dashboard", 
        "Performance Analytics"
    ]
)
st.sidebar.divider()
st.sidebar.markdown("**Team:** Group 81 | AIMLCZG537")

# ----------------- MODULE 1: DASHBOARD -----------------
if app_mode == "Dashboard":
    st.markdown("### System Dashboard")
    
    docs_df = st.session_state['documents_df']
    meta_df = st.session_state['metadata_df']
    miner = st.session_state['miner']
    
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(f"""<div class="stat-box"><div class="stat-num">{len(docs_df)}</div><div class="stat-label">Total Documents</div></div>""", unsafe_allow_html=True)
    c2.markdown(f"""<div class="stat-box"><div class="stat-num">{len(miner.feature_names) if miner and miner.feature_names is not None else 0}</div><div class="stat-label">Indexed Terms</div></div>""", unsafe_allow_html=True)
    c3.markdown(f"""<div class="stat-box"><div class="stat-num">{meta_df['Category'].nunique() if 'Category' in meta_df.columns else 1}</div><div class="stat-label">Distinct Categories</div></div>""", unsafe_allow_html=True)
    c4.markdown(f"""<div class="stat-box"><div class="stat-num">{meta_df['Source'].nunique() if 'Source' in meta_df.columns else 1}</div><div class="stat-label">Heterogeneous Sources</div></div>""", unsafe_allow_html=True)
    
    st.markdown("---")
    col_d1, col_d2 = st.columns([1, 1])
    with col_d1:
        st.markdown("#### Document Distribution by Category")
        if 'Category' in meta_df.columns:
            cat_counts = meta_df['Category'].value_counts()
            st.bar_chart(cat_counts)
    with col_d2:
        st.markdown("#### Data Sources Breakdown")
        if 'Source' in meta_df.columns:
            src_counts = meta_df['Source'].value_counts()
            st.bar_chart(src_counts)
            
    st.markdown("#### Corpus Overview")
    merged = pd.merge(meta_df, docs_df, on="Doc_ID")
    st.dataframe(merged[['Doc_ID', 'Title', 'Category', 'Source', 'URL']], use_container_width=True, hide_index=True)

# ----------------- MODULE 2: CRAWLING & INGESTION -----------------
elif app_mode == "Crawling & Ingestion":
    st.markdown("### Data Acquisition & Ingestion")
    st.write("Acquire information from heterogeneous sources through Kaggle API datasets and live RSS web crawling with MD5 duplicate detection.")
    
    tab1, tab2 = st.tabs(["Kaggle Public Dataset API", "Live Web Crawler"])
    
    with tab1:
        st.markdown("#### Download BBC News Dataset from Kaggle")
        kaggle_limit = st.slider("Document Ingestion Limit:", min_value=50, max_value=1000, value=300, step=50)
        if st.button("Fetch & Ingest Kaggle Dataset", type="primary"):
            with st.spinner("Downloading and processing Kaggle dataset (hgultekin/bbcnewsarchive)..."):
                ingest = HybridDataIngestion()
                ingest.fetch_kaggle_dataset(limit=kaggle_limit)
                meta_df, docs_df = ingest.save()
                
                st.session_state['documents_df'] = docs_df
                st.session_state['metadata_df'] = meta_df
                
                miner = TextMiner(docs_df, meta_df)
                tfidf_mat = miner.build_features(strategy='lemmatize')
                st.session_state['miner'] = miner
                st.session_state['tfidf_matrix'] = tfidf_mat
                st.session_state['search_engine'] = SearchEngine(miner.vectorizer, tfidf_mat, docs_df, meta_df)
                st.success(f"Successfully ingested {len(docs_df)} real Kaggle documents!")
                st.rerun()

    with tab2:
        st.markdown("#### Live RSS / Web Crawler")
        seeds = st.text_area(
            "Live Seed URLs (one per line):", 
            "https://feeds.bbci.co.uk/news/business/rss.xml\nhttps://economictimes.indiatimes.com/markets/rssfeeds/2146842.cms"
        )
        depth = st.slider("Crawl Depth:", 1, 3, 1)
        max_art = st.slider("Max Live Articles to Fetch:", 5, 30, 15)
        
        if st.button("Run Live Web Crawler"):
            with st.spinner("Crawling live sources and eliminating duplicates..."):
                seed_list = [u.strip() for u in seeds.split("\n") if u.strip()]
                ingest = HybridDataIngestion()
                
                if os.path.exists("data/documents.csv"):
                    ingest.documents = pd.read_csv("data/documents.csv").to_dict('records')
                    ingest.metadata = pd.read_csv("data/metadata.csv").to_dict('records')
                    for d in ingest.documents:
                        ingest.document_hashes.add(ingest.generate_content_hash(d['Content']))
                        
                ingest.crawl_live_sources(seed_urls=seed_list, max_depth=depth, max_articles=max_art)
                meta_df, docs_df = ingest.save()
                
                st.session_state['documents_df'] = docs_df
                st.session_state['metadata_df'] = meta_df
                
                miner = TextMiner(docs_df, meta_df)
                tfidf_mat = miner.build_features(strategy='lemmatize')
                st.session_state['miner'] = miner
                st.session_state['tfidf_matrix'] = tfidf_mat
                st.session_state['search_engine'] = SearchEngine(miner.vectorizer, tfidf_mat, docs_df, meta_df)
                st.success(f"Corpus updated! Total unique documents: {len(docs_df)}")
                st.rerun()

    st.markdown("---")
    st.markdown("#### Separately Stored Metadata")
    st.dataframe(st.session_state['metadata_df'], use_container_width=True, hide_index=True)

# ----------------- MODULE 3: INDEX MANAGEMENT -----------------
elif app_mode == "Index Management":
    st.markdown("### Text Mining & Preprocessing Framework")
    
    col_im1, col_im2 = st.columns([1, 2])
    
    with col_im1:
        st.markdown("#### Index Configuration")
        strategy = st.selectbox("Token Transformation:", ["lemmatize", "stem", "none"])
        max_feat = st.slider("Max Features:", 100, 3000, 800, step=100)
        
        if st.button("Rebuild Index Matrix", type="primary", use_container_width=True):
            with st.spinner("Processing text and vectorizing..."):
                miner = TextMiner(st.session_state['documents_df'], st.session_state['metadata_df'])
                tfidf_mat = miner.build_features(strategy=strategy, max_features=max_feat)
                st.session_state['miner'] = miner
                st.session_state['tfidf_matrix'] = tfidf_mat
                st.session_state['search_engine'] = SearchEngine(miner.vectorizer, tfidf_mat, miner.df, st.session_state['metadata_df'])
                st.success("TF-IDF Inverted Index successfully generated!")

    with col_im2:
        st.markdown("#### Strategy Comparison (Comparative Analysis)")
        comp_df = st.session_state['miner'].compare_strategies()
        st.dataframe(comp_df, use_container_width=True, hide_index=True)
        st.bar_chart(comp_df.set_index("Strategy")["Unique_Vocabulary_Size"])

    st.markdown("---")
    st.markdown("#### Dynamic Document Profiling & Keyword Extraction")
    doc_ids = st.session_state['documents_df']['Doc_ID'].tolist()
    sel_doc = st.selectbox("Select a Document to Profile:", doc_ids)
    doc_idx = doc_ids.index(sel_doc)
    
    kw_list = st.session_state['miner'].extract_top_keywords(doc_idx, top_k=8)
    if kw_list:
        df_kw = pd.DataFrame(kw_list, columns=["Keyword", "TF-IDF Weight"])
        c_k1, c_k2 = st.columns([1, 1])
        with c_k1:
            st.dataframe(df_kw, use_container_width=True, hide_index=True)
        with c_k2:
            st.bar_chart(df_kw.set_index("Keyword"))

    st.markdown("---")
    st.markdown("#### Document Classification Baseline")
    if st.button("Train Naive Bayes Classifier on Corpus Categories"):
        acc, rep_df = st.session_state['miner'].train_classifier()
        if acc is not None:
            st.success(f"Classification Model Accuracy: {acc}%")
            st.dataframe(rep_df, use_container_width=True, hide_index=True)
        else:
            st.warning(rep_df)

# ----------------- MODULE 4: SEARCH INTERFACE -----------------
elif app_mode == "Search Interface":
    st.markdown("### Ranked Search Interface")
    
    col_s1, col_s2 = st.columns([3, 1])
    query = col_s1.text_input("Enter Search Query:", placeholder="e.g. technology growth, market profit, sports match")
    k_res = col_s2.number_input("Top Results (K):", 1, 15, 5)
    
    if query:
        res = st.session_state['search_engine'].search(query, top_k=k_res)
        st.markdown(f"#### Ranked Search Results for: *'{query}'*")
        
        if not res.empty:
            for _, r in res.iterrows():
                st.markdown(f"""
                <div class="doc-card">
                    <div class="doc-title"><a href="{r['URL']}" target="_blank" style="text-decoration:none; color:#1E3A8A;">{r['Title']}</a></div>
                    <div class="doc-body">{r['Content_Snippet']}</div>
                    <div>
                        <span class="badge">Relevance Score: {r['Relevance_Score']}</span>
                        <span class="badge">Category: {r['Category']}</span>
                        <span class="badge">ID: {r['Doc_ID']}</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("No matching documents found in corpus.")

# ----------------- MODULE 5: RANKING VISUALIZATION -----------------
elif app_mode == "Ranking Visualization":
    st.markdown("### Graph-Based Ranking & PageRank Optimization")
    st.write("Demonstrates how PageRank authority weighting influences and optimizes cosine similarity rankings.")
    
    col_rk1, col_rk2 = st.columns([1, 2])
    with col_rk1:
        alpha = st.slider("Alpha (Relevance vs. PageRank Authority):", 0.0, 1.0, 0.65, 0.05)
        pr_query = st.text_input("Query for Ranking Comparison:", "business economy")
        run_btn = st.button("Compute Hybrid Rankings", type="primary", use_container_width=True)
        
    with col_rk2:
        if run_btn or pr_query:
            hybrid_res = st.session_state['search_engine'].intelligent_search(pr_query, top_k=6, alpha=alpha)
            if not hybrid_res.empty:
                st.markdown("#### Combined Ranking Results")
                st.dataframe(
                    hybrid_res[["Doc_ID", "Title", "Cosine_Score", "PageRank_Score", "Hybrid_Rank_Score"]],
                    use_container_width=True,
                    hide_index=True
                )
                
                st.markdown("#### Cosine Relevance vs. Hybrid Score Comparison")
                chart_df = hybrid_res.set_index("Doc_ID")[["Cosine_Score", "PageRank_Score", "Hybrid_Rank_Score"]]
                st.bar_chart(chart_df)
            else:
                st.info("No documents matched the query terms.")

# ----------------- MODULE 6: RECOMMENDATION PANEL -----------------
elif app_mode == "Recommendation Panel":
    st.markdown("### Content-Based & Hybrid Recommender System")
    
    rec_type = st.radio("Recommendation Algorithm:", ["Content-Based (TF-IDF Similarity)", "Hybrid (Content + Category Affinity)"], horizontal=True)
    
    docs_list = st.session_state['documents_df']['Doc_ID'].tolist()
    meta_df = st.session_state['metadata_df']
    
    doc_titles = {}
    for did in docs_list:
        m = meta_df[meta_df['Doc_ID'] == did]
        title = m['Title'].values[0] if not m.empty else did
        doc_titles[did] = f"{did} - {title[:50]}"
        
    col_rc1, col_rc2 = st.columns([2, 1])
    selected_did = col_rc1.selectbox("Select Target Article:", docs_list, format_func=lambda x: doc_titles.get(x, x))
    top_k_rec = col_rc2.slider("Recommendations Count (K):", 1, 10, 4)
    
    if st.button("Generate Recommendations", type="primary"):
        target_idx = docs_list.index(selected_did)
        recommender = RecommenderSystem(st.session_state['tfidf_matrix'], st.session_state['documents_df'], st.session_state['metadata_df'])
        
        if "Content-Based" in rec_type:
            recs_df = recommender.get_content_based_recommendations(target_doc_index=target_idx, top_k=top_k_rec)
        else:
            recs_df = recommender.get_hybrid_recommendations(target_doc_index=target_idx, top_k=top_k_rec)
            
        st.markdown(f"#### Top Recommendations for `{selected_did}`")
        if not recs_df.empty:
            for _, r in recs_df.iterrows():
                score = r['Similarity_Score'] if 'Similarity_Score' in r else r['Hybrid_Score']
                st.markdown(f"""
                <div class="doc-card">
                    <div class="doc-title"><a href="{r['URL']}" target="_blank" style="text-decoration:none; color:#1E3A8A;">{r['Title']}</a></div>
                    <div class="doc-body">{r['Content_Snippet']}</div>
                    <div>
                        <span class="badge">Match Score: {score}</span>
                        <span class="badge">Category: {r['Category']}</span>
                        <span class="badge">Doc ID: {r['Doc_ID']}</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
            st.markdown("#### Similarity Score Distribution")
            score_col = 'Similarity_Score' if 'Similarity_Score' in recs_df.columns else 'Hybrid_Score'
            st.bar_chart(recs_df.set_index("Doc_ID")[score_col])
        else:
            st.info("No similar documents meet the threshold.")

# ----------------- MODULE 7: EVALUATION DASHBOARD -----------------
elif app_mode == "Evaluation Dashboard":
    st.markdown("### Information Retrieval Evaluation Framework")
    st.write("Dynamic evaluation of retrieval effectiveness across Precision@K, Recall@K, F1-Score, MAP, MRR, and NDCG.")
    
    k_eval = st.slider("Evaluation Cutoff (K):", 1, 10, 5)
    
    if st.button("Execute Live Evaluation Across Real Queries", type="primary"):
        evaluator = IREvaluator()
        metrics_df, summary = evaluator.evaluate_live_corpus(
            search_engine=st.session_state['search_engine'],
            metadata_df=st.session_state['metadata_df'],
            k=k_eval
        )
        
        c_m1, c_m2 = st.columns(2)
        c_m1.markdown(f"""<div class="stat-box"><div class="stat-num">{summary['MAP']}</div><div class="stat-label">Mean Average Precision (MAP)</div></div>""", unsafe_allow_html=True)
        c_m2.markdown(f"""<div class="stat-box"><div class="stat-num">{summary['MRR']}</div><div class="stat-label">Mean Reciprocal Rank (MRR)</div></div>""", unsafe_allow_html=True)
        
        st.markdown("---")
        st.markdown("#### Query-Level IR Metric Results")
        st.dataframe(metrics_df, use_container_width=True, hide_index=True)
        
        st.markdown(f"#### Precision@{k_eval} vs Recall@{k_eval} Comparison")
        chart_eval = metrics_df.set_index("Query")[[f"Precision@{k_eval}", f"Recall@{k_eval}", f"NDCG@{k_eval}"]]
        st.bar_chart(chart_eval)

# ----------------- MODULE 8: PERFORMANCE ANALYTICS -----------------
elif app_mode == "Performance Analytics":
    st.markdown("### Corpus Characteristics & Term Analytics")
    
    miner = st.session_state['miner']
    if miner is not None and miner.tfidf_matrix is not None:
        top_terms_df = miner.get_term_frequency_df(top_n=15)
        
        st.markdown("#### Top 15 Informative Terms in Corpus (Cumulative TF-IDF)")
        st.bar_chart(top_terms_df.set_index("Term"))
        
        col_pa1, col_pa2 = st.columns(2)
        with col_pa1:
            st.markdown("#### Term Weight Distribution Table")
            st.dataframe(top_terms_df, use_container_width=True, hide_index=True)
        with col_pa2:
            st.markdown("#### Inverted Index Architecture")
            mat = miner.tfidf_matrix
            sparsity = 1.0 - (mat.nnz / (mat.shape[0] * mat.shape[1]))
            st.write(f"• **Corpus Document Count ($N$):** {mat.shape[0]}")
            st.write(f"• **Vocabulary Dimensions ($V$):** {mat.shape[1]}")
            st.write(f"• **Non-Zero Entries:** {mat.nnz}")
            st.write(f"• **Index Sparsity:** {round(sparsity * 100, 2)}%")
            st.write("• **Weighting Scheme:** TF-IDF with sublinear term frequency scaling.")