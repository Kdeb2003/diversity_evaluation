# poetry_evaluator.py

import os
import json
import string
import numpy as np
import torch
from datasets import load_from_disk, Dataset
from matplotlib import pyplot as plt
from scipy.stats import wasserstein_distance, normaltest
from lexical_diversity import lex_div as lex
import difflib

# Topic model
import spacy
import gensim.corpora as corpora
from gensim.models import LdaMulticore, CoherenceModel
import pyLDAvis
import pyLDAvis.gensim_models

# Semantic similarity
from sentence_transformers import SentenceTransformer, util
import shutil 
import datetime


# ---------------------------
# Helper functions
# ---------------------------
def flatten_list(_2d_list):
    flat_list = []
    for element in _2d_list:
        if isinstance(element, list):
            for item in element:
                flat_list.append(item)
        else:
            flat_list.append(element)
    return flat_list

def join(examples):
    examples['text'] = examples['poem'].split('\n')
    return examples


# ---------------------------
# Main Evaluator Class
# ---------------------------
class PoetryEvaluator:
    def __init__(self, training_data_path, save_dir="./results", lang="en", device="cuda:0"):
        """
        Initialize the evaluator.
        
        Parameters:
        ----------
        training_data_path : str
            Path to HuggingFace dataset of training quatrains (preprocessed)
        save_dir : str
            Directory to save evaluation outputs (json, plots, etc.)
        lang : str
            Language of poems ('en' or 'de')
        device : str
            "cuda:0" or "cpu" for embeddings
        """
        self.training_data_path = training_data_path  # HuggingFace dataset (processed training set)
        self.save_dir = save_dir
        self.lang = lang
        self.device = device
        os.makedirs(self.save_dir, exist_ok=True)

        # cache for training embeddings
        self._train_embeddings = None


    # ---------------------------
    # Input Handling
    # ---------------------------
    def poems_to_dataset(self, poems):
        """
        Convert list of poems (strings) into HuggingFace dataset with 'poem' and 'length'
        """
        data = []
        for poem in poems:
            token_count = len(poem.split())
            data.append({"poem": poem, "length": token_count})
        return Dataset.from_list(data)


    # ---------------------------
    # Length Diversity
    # ---------------------------
    def evaluate_length(self, sample_path):
        ds_train = load_from_disk(self.training_data_path)
        ds_sample = load_from_disk(sample_path)

        len_train = ds_train['length']
        len_sample = ds_sample['length']

        results = {
            "mean": float(np.mean(len_sample)),
            "std": float(np.std(len_sample)),
            "min": int(np.min(len_sample)),
            "max": int(np.max(len_sample)),
        }

        min_len = min(np.min(len_train), np.min(len_sample))
        max_len = max(np.max(len_train), np.max(len_sample))
        hist_train, _ = np.histogram(len_train, bins=30, range=[min_len, max_len], density=True)
        hist_sample, _ = np.histogram(len_sample, bins=30, range=[min_len, max_len], density=True)
        minima = np.minimum(hist_train, hist_sample)
        intersection = np.sum(minima) / np.sum(hist_sample)
        results["histogram_intersection"] = float(intersection)

        results["wasserstein_distance"] = float(wasserstein_distance(len_train, len_sample))

        fig = plt.figure(figsize=(5,4))
        plt.style.use('seaborn-v0_8-whitegrid')
        plt.hist(len_sample, bins=30, facecolor='#2ab0ff', edgecolor='#169acf', linewidth=0.5, density=True)
        plt.xlabel("Quatrain Length", fontsize=17)
        plt.ylabel("Density", fontsize=17)
        fig_path = os.path.join(self.save_dir, f"{self.lang}-length-hist.png")
        fig.savefig(fig_path, dpi=100)
        plt.close(fig)

        return results


    # ---------------------------
    # Lexical Diversity
    # ---------------------------
    def _tokenize(self, quatrains):
        tokens = []
        flat = flatten_list(quatrains.map(join)['text'])
        for quatrain in flat:
            tokens.append(quatrain.split())   # ✅ just split into words
        return tokens


    def _averaged_ttr(self, sentence_tokens):
        ttr = 0
        for sentence in sentence_tokens:
            ttr += lex.ttr(sentence)
        return ttr / len(sentence_tokens)

    def evaluate_lexical(self, sample_path):
        ds_sample = load_from_disk(sample_path)
        sentence_tokens = self._tokenize(ds_sample)
        tokens = flatten_list(sentence_tokens)

        avg_ttr = self._averaged_ttr(sentence_tokens)
        mattr = lex.mattr(tokens, window_length=35)
        mtld = lex.mtld(tokens)
        hdd = lex.hdd(tokens)

        results = {
            "averaged_ttr": float(avg_ttr),
            "mattr": float(mattr),
            "mtld": float(mtld),
            "hdd": float(hdd)
        }

        out_file = os.path.join(self.save_dir, "lexical_results.json")
        with open(out_file, "w") as f:
            json.dump(results, f, indent=4)

        return results


    # ---------------------------
    # Topic Diversity
    # ---------------------------
    def _flemmatize(self, flat_corpus, lang):
        punct = string.punctuation + '“”’‘—'
        if lang == "en":
            nlp = spacy.load("en_core_web_sm")
            stopWords = list(nlp.Defaults.stop_words)
        else:
            nlp = spacy.load("de_core_news_sm")
            stopWords = list(nlp.Defaults.stop_words)

        stopWords = set(stopWords)
        res = []
        for entry in flat_corpus:
            doc = nlp(entry)
            lemmas = [token.lemma_ for token in doc]
            a_lemmas = [lemma.lower() for lemma in lemmas if lemma.isalpha()]
            wordsFiltered = [w for w in a_lemmas if w not in stopWords and w not in punct and len(w) > 3]
            res.append(wordsFiltered)
        return res

    def evaluate_topic(self, sample_path, min_topics=50, max_topics=150, step=10, workers=4):
        ds = load_from_disk(sample_path)
        ds = flatten_list(flatten_list(ds.map(join)['text']))

        texts = self._flemmatize(ds, lang=self.lang)
        id2word = corpora.Dictionary(texts)
        corpus = [id2word.doc2bow(text) for text in texts]

        coherence_values = []
        model_list = []
        for num_topics in range(min_topics, max_topics, step):
            model = LdaMulticore(workers=workers, corpus=corpus, num_topics=num_topics, id2word=id2word)
            model_list.append(model)
            coherencemodel = CoherenceModel(model=model, texts=texts, dictionary=id2word, coherence='c_v')
            coherence_values.append(coherencemodel.get_coherence())

        max_coh = max(coherence_values)
        best_index = coherence_values.index(max_coh)
        optimal_model = model_list[best_index]
        num_topics = optimal_model.get_topics().shape[0]

        results = {
            "best_num_topics": num_topics,
            "best_coherence": float(max_coh),
        }

        fig = plt.figure(figsize=(5,4))
        plt.style.use('seaborn-v0_8-whitegrid')
        x = range(min_topics, max_topics, step)
        plt.plot(x, coherence_values)
        plt.xlabel("Topics", fontsize=17)
        plt.ylabel("Coherence score", fontsize=17)
        fig_path = os.path.join(self.save_dir, "topic_coherence.png")
        fig.savefig(fig_path, dpi=100)
        plt.close(fig)

        vis = pyLDAvis.gensim_models.prepare(optimal_model, corpus, id2word, mds='mmds')
        pyLDAvis.save_html(vis, os.path.join(self.save_dir, "topic_vis.html"))

        return results


    # ---------------------------
    # Semantic Similarity
    # ---------------------------
    def _create_corpus_embeddings(self, save=True):
        """Compute embeddings for training data (cached)."""
        if self._train_embeddings is not None:
            return self._train_embeddings

        ds = load_from_disk(self.training_data_path)
        sentences = flatten_list(ds.map(join)['text'])

        model = SentenceTransformer('distiluse-base-multilingual-cased-v1')
        embeddings = model.encode(sentences, convert_to_tensor=True, device=self.device)

        if save:
            torch.save(embeddings, os.path.join(self.save_dir, f"{self.lang}-QuaTrain.pt"))

        self._train_embeddings = embeddings
        return embeddings

    def _max_sim_dist(self, embeddings, sample_path):
        model = SentenceTransformer('distiluse-base-multilingual-cased-v1')
        ds_sample = load_from_disk(sample_path)
        sentences = flatten_list(ds_sample.map(join)['text'])

        sims = []
        for sentence in sentences:
            emb = model.encode(sentence, convert_to_tensor=True, device=self.device)
            cos_scores = util.pytorch_cos_sim(emb, embeddings)[0].cpu().numpy()
            sims.append(np.max(cos_scores))
        return np.array(sims)

    def evaluate_semantic(self, sample_path):
        """Evaluate semantic similarity metrics."""
        emb = self._create_corpus_embeddings()
        sims = self._max_sim_dist(emb, sample_path)

        results = {
            "mean": float(np.mean(sims)),
            "std": float(np.std(sims)),
            "min": float(np.min(sims)),
            "max": float(np.max(sims)),
            "dagostino_p": float(normaltest(sims).pvalue)
        }

        fig = plt.figure(figsize=(5,4))
        plt.style.use('seaborn-v0_8-whitegrid')
        plt.hist(sims, bins=30, facecolor='#2ab0ff', edgecolor='#169acf', linewidth=0.5)
        plt.xlabel("Cosine Similarity", fontsize=17)
        plt.ylabel("Frequency", fontsize=17)
        fig_path = os.path.join(self.save_dir, "semantic_similarity.png")
        fig.savefig(fig_path, dpi=100)
        plt.close(fig)

        return results


    # ---------------------------
    # Memorization (next to add)
    # ---------------------------
    def evaluate_memorization(self, sample_path, cutoff=0.7, num_to_test=None):
        """
        Evaluate memorization rate: fraction of generated quatrains
        that are near-duplicates of training quatrains.
        
        Parameters:
        ----------
        sample_path : str
            Path to generated sample dataset
        cutoff : float
            Similarity threshold (0.0 - 1.0)
        num_to_test : int or None
            If set, only test first N samples for speed
        
        Returns:
        -------
        memorization_rate : float
        """
        # Load training quatrains
        ds_train = load_from_disk(self.training_data_path)
        train_quatrains = flatten_list(ds_train.map(join)['text'])

        # Load generated sample
        ds_sample = load_from_disk(sample_path)
        if num_to_test:
            ds_sample = ds_sample.filter(lambda _, idx: idx < num_to_test, with_indices=True)
        sample_quatrains = flatten_list(ds_sample.map(join)['text'])

        # Count how many are memorized
        num_copied = 0
        for quatrain in sample_quatrains:
            if difflib.get_close_matches(quatrain, train_quatrains, n=1, cutoff=cutoff):
                num_copied += 1

        memorization_rate = num_copied / len(sample_quatrains)

        # Save to JSON
        results = {"memorization_rate": float(memorization_rate)}
        out_file = os.path.join(self.save_dir, "memorization.json")
        with open(out_file, "w") as f:
            json.dump(results, f, indent=4)

        return results
    # ---------------------------
    # Meter & Rhyme (later)
    # ---------------------------
    def evaluate_poems(self, poems):
        dataset = self.poems_to_dataset(poems)

        # ✅ Use a unique temp folder name each run
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        tmp_path = os.path.join(self.save_dir, f"tmp_sample_{timestamp}")

        # ✅ Ensure any leftover path with same name is removed
        if os.path.exists(tmp_path):
            shutil.rmtree(tmp_path)
        
        dataset.save_to_disk(tmp_path)

        results = {
            "length": self.evaluate_length(tmp_path),
            "lexical": self.evaluate_lexical(tmp_path),
            "topic": self.evaluate_topic(tmp_path),
            "semantic": self.evaluate_semantic(tmp_path),
            "memorization": self.evaluate_memorization(tmp_path),
        }

        return results
