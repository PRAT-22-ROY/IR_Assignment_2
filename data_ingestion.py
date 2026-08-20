import os
import sys
import time
import hashlib
from urllib.parse import urlparse, urljoin
import pandas as pd
import requests
from bs4 import BeautifulSoup
import kagglehub

class HybridDataIngestion:
    def __init__(self, output_dir="data"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self.visited_urls = set()
        self.document_hashes = set()
        self.metadata = []
        self.documents = []

    def generate_content_hash(self, text):
        """Generates an MD5 hash to filter duplicate/near-duplicate documents."""
        return hashlib.md5(text.encode('utf-8')).hexdigest()

    def fetch_kaggle_dataset(self, limit=500):
        """
        Downloads and ingests the public BBC News dataset from Kaggle via API.
        Dataset: https://www.kaggle.com/datasets/hgultekin/bbcnewsarchive
        """
        print("Downloading Kaggle dataset (hgultekin/bbcnewsarchive) via API...")
        path = kagglehub.dataset_download("hgultekin/bbcnewsarchive")
        
        # Locate the CSV file inside the downloaded path
        csv_file = None
        for root, _, files in os.walk(path):
            for f in files:
                if f.endswith('.csv'):
                    csv_file = os.path.join(root, f)
                    break
        
        if not csv_file:
            print("CSV file not found in downloaded Kaggle archive.")
            return

        df_raw = pd.read_csv(csv_file, sep='\t' if '\t' in open(csv_file, errors='ignore').readline() else ',')
        
        # Standardize column naming
        content_col = 'content' if 'content' in df_raw.columns else ('text' if 'text' in df_raw.columns else df_raw.columns[-1])
        title_col = 'title' if 'title' in df_raw.columns else None
        cat_col = 'category' if 'category' in df_raw.columns else None
        
        count = 0
        for idx, row in df_raw.iterrows():
            if count >= limit:
                break
                
            text = str(row[content_col]).strip()
            if not text or len(text) < 40:
                continue
                
            chash = self.generate_content_hash(text)
            if chash in self.document_hashes:
                continue
                
            self.document_hashes.add(chash)
            doc_id = f"KAGGLE_{count + 1:04d}"
            title = str(row[title_col]) if title_col else f"{str(row.get(cat_col, 'News')).capitalize()} Article {count + 1}"
            category = str(row.get(cat_col, "General"))

            # Store metadata separately from document contents
            self.metadata.append({
                "Doc_ID": doc_id,
                "Title": title,
                "Category": category,
                "Source": "Kaggle Public Dataset (BBC News)",
                "URL": "https://www.kaggle.com/datasets/hgultekin/bbcnewsarchive",
                "Date_Scraped": "2026-08-20 12:00:00"
            })
            
            self.documents.append({
                "Doc_ID": doc_id,
                "Content": text
            })
            count += 1
            
        print(f"Loaded {count} documents from Kaggle dataset.")

    def crawl_live_sources(self, seed_urls, max_depth=1, max_articles=20):
        """
        Crawls live web sources to supplement the static Kaggle dataset.
        """
        print("Crawling live heterogeneous sources...")
        queue = [(url, 0) for url in seed_urls]
        articles_crawled = 0

        while queue and articles_crawled < max_articles:
            current_url, current_depth = queue.pop(0)
            
            if current_depth > max_depth or current_url in self.visited_urls:
                continue
                
            self.visited_urls.add(current_url)
            
            try:
                resp = requests.get(current_url, timeout=5)
                if resp.status_code != 200:
                    continue
                
                # Check for RSS XML feed
                if 'xml' in current_url or 'rss' in current_url:
                    soup = BeautifulSoup(resp.content, 'xml')
                    for item in soup.find_all('item'):
                        link = item.find('link')
                        if link and link.text.strip() not in self.visited_urls:
                            queue.append((link.text.strip(), current_depth + 1))
                    continue

                # HTML extraction
                soup = BeautifulSoup(resp.text, 'html.parser')
                title_tag = soup.find('title')
                title = title_tag.text.strip() if title_tag else "Live Web Article"
                
                paragraphs = [p.text.strip() for p in soup.find_all('p') if len(p.text.strip()) > 35]
                body_text = " ".join(paragraphs)
                
                if not body_text:
                    continue
                    
                chash = self.generate_content_hash(body_text)
                if chash in self.document_hashes:
                    continue
                    
                self.document_hashes.add(chash)
                doc_id = f"LIVE_{len(self.documents) + 1:04d}"
                
                self.metadata.append({
                    "Doc_ID": doc_id,
                    "Title": title,
                    "Category": "Live News",
                    "Source": "Live Web Crawler",
                    "URL": current_url,
                    "Date_Scraped": time.strftime('%Y-%m-%d %H:%M:%S')
                })
                
                self.documents.append({
                    "Doc_ID": doc_id,
                    "Content": body_text
                })
                articles_crawled += 1

            except Exception as e:
                print(f"Error crawling {current_url}: {e}")

    def save(self):
        """Saves metadata and contents to separate CSV files."""
        meta_df = pd.DataFrame(self.metadata)
        docs_df = pd.DataFrame(self.documents)
        
        meta_df.to_csv(os.path.join(self.output_dir, "metadata.csv"), index=False)
        docs_df.to_csv(os.path.join(self.output_dir, "documents.csv"), index=False)
        print(f"Saved {len(docs_df)} documents and separate metadata files in '{self.output_dir}/'.")
        return meta_df, docs_df


if __name__ == "__main__":
    ingestion = HybridDataIngestion()
    
    # 1. Fetch from Kaggle API
    ingestion.fetch_kaggle_dataset(limit=300)
    
    # 2. Fetch live web feed
    live_feeds = [
        "https://feeds.bbci.co.uk/news/business/rss.xml",
        "https://economictimes.indiatimes.com/markets/rssfeeds/2146842.cms"
    ]
    ingestion.crawl_live_sources(seed_urls=live_feeds, max_depth=1, max_articles=15)
    
    # 3. Save separated files
    ingestion.save()