import re
import numpy as np
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer, PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

# Download required NLTK resources quietly
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

class TextMiner:
    def __init__(self, documents_df, metadata_df=None):
        """
        Initializes the TextMiner with documents dataframe and optional metadata dataframe.
        """
        self.df = documents_df.copy()
        self.meta_df = metadata_df.copy() if metadata_df is not None else None
        
        # Merge category if available in metadata
        if self.meta_df is not None and 'Category' in self.meta_df.columns and 'Category' not in self.df.columns:
            self.df = pd.merge(self.df, self.meta_df[['Doc_ID', 'Category']], on='Doc_ID', how='left')
            
        self.stop_words = set(stopwords.words('english'))
        self.stop_words.update(['said', 'mr', 'year', 'also', 'would', 'new', 'one', 'could', 'say', 'two', 'last', 'index'])
        
        self.lemmatizer = WordNetLemmatizer()
        self.stemmer = PorterStemmer()
        self.vectorizer = None
        self.tfidf_matrix = None
        self.feature_names = None

    def preprocess_text(self, text, strategy='lemmatize'):
        """
        Tokenizes and cleans text based on chosen normalization strategy.
        """
        if not isinstance(text, str):
            return ""
        text = text.lower()
        text = re.sub(r'[^a-z\s]', ' ', text)
        tokens = text.split()
        
        if strategy == 'lemmatize':
            clean_tokens = [self.lemmatizer.lemmatize(w) for w in tokens if w not in self.stop_words and len(w) > 2]
        elif strategy == 'stem':
            clean_tokens = [self.stemmer.stem(w) for w in tokens if w not in self.stop_words and len(w) > 2]
        else:
            clean_tokens = [w for w in tokens if w not in self.stop_words and len(w) > 2]
            
        return " ".join(clean_tokens)

    def build_features(self, strategy='lemmatize', max_features=1000):
        """
        Transforms raw text into structured TF-IDF feature matrices.
        """
        self.df['Processed_Content'] = self.df['Content'].apply(lambda x: self.preprocess_text(x, strategy))
        self.vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2))
        self.tfidf_matrix = self.vectorizer.fit_transform(self.df['Processed_Content'])
        self.feature_names = np.array(self.vectorizer.get_feature_names_out())
        return self.tfidf_matrix

    def extract_top_keywords(self, doc_idx, top_k=6):
        """
        Profiles a document by extracting terms with highest TF-IDF weights.
        """
        if self.tfidf_matrix is None or doc_idx >= self.tfidf_matrix.shape[0]:
            return []
        row = self.tfidf_matrix.getrow(doc_idx).toarray()[0]
        top_indices = row.argsort()[-top_k:][::-1]
        return [(self.feature_names[i], round(float(row[i]), 4)) for i in top_indices if row[i] > 0]

    def get_term_frequency_df(self, top_n=20):
        """
        Returns top corpus terms ranked by cumulative TF-IDF score.
        """
        if self.tfidf_matrix is None:
            return pd.DataFrame()
        sum_scores = np.array(self.tfidf_matrix.sum(axis=0)).flatten()
        top_indices = sum_scores.argsort()[-top_n:][::-1]
        
        return pd.DataFrame({
            "Term": self.feature_names[top_indices],
            "Cumulative_TFIDF": sum_scores[top_indices]
        })

    def compare_strategies(self):
        """
        Compares preprocessing strategies across vocabulary dimensionality and matrix sparsity.
        """
        results = []
        for strat in ['lemmatize', 'stem', 'none']:
            processed = self.df['Content'].apply(lambda x: self.preprocess_text(x, strat))
            vec = TfidfVectorizer(ngram_range=(1, 2))
            mat = vec.fit_transform(processed)
            sparsity = 1.0 - (mat.nnz / (mat.shape[0] * mat.shape[1]))
            results.append({
                "Strategy": strat.capitalize(),
                "Unique_Vocabulary_Size": mat.shape[1],
                "Matrix_Sparsity": round(sparsity * 100, 2),
                "Total_Tokens": mat.nnz
            })
        return pd.DataFrame(results)

    def train_classifier(self):
        """
        Trains a Naive Bayes classifier on category metadata.
        """
        if 'Category' not in self.df.columns or self.df['Category'].nunique() < 2:
            return None, "Corpus requires at least 2 labeled categories for classification."
        
        valid_cats = self.df['Category'].value_counts()[lambda x: x >= 2].index
        filtered_df = self.df[self.df['Category'].isin(valid_cats)]
        
        if len(filtered_df) < 6:
            return None, "Insufficient categorized samples to train classifier."
            
        X = self.vectorizer.transform(filtered_df['Processed_Content'])
        y = filtered_df['Category']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
        clf = MultinomialNB()
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True)
        report_df = pd.DataFrame(report).transpose().reset_index().rename(columns={'index': 'Class'})
        
        return round(acc * 100, 2), report_df