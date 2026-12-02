import os

# LDA uses multiprocessing; prevent tokenizer thread pools from being
# inherited across forks, which can otherwise cause warnings or deadlocks.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
from sklearn.preprocessing import normalize
from sklearn.feature_extraction.text import TfidfVectorizer
from gensim import corpora
from gensim.models.ldamulticore import LdaMulticore
from gensim.utils import simple_preprocess
from nltk.corpus import stopwords
import torch
from sentence_transformers import SentenceTransformer
from adapters import AutoAdapterModel
from transformers import AutoTokenizer

RANDOM_SEED = 11

def _score(proposals, reviewer_groups, aggregation, top_k):
    """Compare proposal vectors with each reviewer's paper vectors."""
    
    proposals = normalize(proposals, norm="l2", axis=1)
    scores = np.zeros((len(reviewer_groups), len(proposals)))
    for row, papers in enumerate(reviewer_groups):
        if len(papers) == 0:
            continue
        papers = normalize(papers, norm="l2", axis=1)
        if aggregation == "mean":
            reviewer = normalize(papers.mean(axis=0, keepdims=True), norm="l2")
            scores[row] = (reviewer @ proposals.T)[0]
        elif aggregation == "max":
            reviewer = normalize(papers.max(axis=0, keepdims=True), norm="l2")
            scores[row] = (reviewer @ proposals.T)[0]
        elif aggregation in {"max_sim", "topk_sim"}:
            similarities = papers @ proposals.T
            if aggregation == "max_sim":
                scores[row] = similarities.max(axis=0)
            else:
                k = min(top_k, len(papers))
                scores[row] = np.sort(similarities, axis=0)[-k:].mean(axis=0)
    return scores


def tfidf(proposal_texts, reviewer_papers, aggregation="mean", top_k=5):
    """Fit TF-IDF and return a reviewer-by-proposal score matrix."""

    papers = [paper for group in reviewer_papers for paper in group]

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    # Fit on both sides of the comparison. Fitting only on proposals drops
    # reviewer-specific vocabulary and can silently turn paper profiles into
    # all-zero vectors.
    vectorizer.fit(proposal_texts)

    proposal_vectors = vectorizer.transform(proposal_texts).toarray()
    paper_vectors = vectorizer.transform(papers).toarray()
    
    groups, start = [], 0
    for reviewer in reviewer_papers:
        groups.append(paper_vectors[start:start + len(reviewer)])
        start += len(reviewer)
    return _score(proposal_vectors, groups, aggregation, top_k)


def lda(proposal_texts, reviewer_papers, num_topics=50, passes=10, aggregation="mean", top_k=5):
    """Fit LDA and return a reviewer-by-proposal score matrix."""
    
    papers = [paper for group in reviewer_papers for paper in group]
    texts = list(proposal_texts) + papers
    
    stop_words = set(stopwords.words("english"))
    
    tokens = [
        [word for word in simple_preprocess(text) if word not in stop_words]
        for text in texts
    ]
    dictionary = corpora.Dictionary(tokens)
    corpus = [dictionary.doc2bow(document) for document in tokens]
    model = LdaMulticore(
        corpus, id2word=dictionary, num_topics=num_topics, passes=passes,
        workers=1, random_state=RANDOM_SEED,
    )
    vectors = np.zeros((len(corpus), num_topics))
    for row, document in enumerate(corpus):
        for topic, probability in model.get_document_topics(
            document, minimum_probability=0
        ):
            vectors[row, topic] = probability
    proposals = vectors[:len(proposal_texts)]
    paper_vectors, start = [], len(proposal_texts)
    for reviewer in reviewer_papers:
        paper_vectors.append(vectors[start:start + len(reviewer)])
        start += len(reviewer)
    return _score(proposals, paper_vectors, aggregation, top_k)


def sentencetransformer(
    proposal_texts, reviewer_papers,
    model_name="sentence-transformers/all-distilroberta-v1",
    aggregation="mean", top_k=5, trust_remote_code=False):
    """Embed with SentenceTransformer and return a score matrix."""

    papers = [paper for group in reviewer_papers for paper in group]
    torch.manual_seed(RANDOM_SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(
        model_name, device=device, trust_remote_code=trust_remote_code
    )
    vectors = model.encode(
        list(proposal_texts) + papers, convert_to_numpy=True
    )
    proposals = vectors[:len(proposal_texts)]
    paper_vectors, start = [], len(proposal_texts)
    for reviewer in reviewer_papers:
        paper_vectors.append(vectors[start:start + len(reviewer)])
        start += len(reviewer)
    return _score(proposals, paper_vectors, aggregation, top_k)


def specter(
    proposal_abstracts, reviewer_paper_abstracts, base_model="allenai/specter2_base", 
    adapter="allenai/specter2", batch_size=8, aggregation="mean", top_k=5):
    """Embed with SPECTER2 and return a reviewer-by-proposal score matrix."""

    papers = [paper for group in reviewer_paper_abstracts for paper in group]
    texts = list(proposal_abstracts) + papers
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoAdapterModel.from_pretrained(base_model)
    model.load_adapter(adapter, source="hf", load_as="specter2", set_active=True)
    model.to(device).eval()
    vectors = []
    for start in range(0, len(texts), batch_size):
        inputs = tokenizer(
            texts[start:start + batch_size], padding=True, truncation=True,
            max_length=512, return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            vectors.append(model(**inputs).last_hidden_state[:, 0].cpu().numpy())
    vectors = np.vstack(vectors)
    proposals = vectors[:len(proposal_abstracts)]
    paper_vectors, start = [], len(proposal_abstracts)
    for reviewer in reviewer_paper_abstracts:
        paper_vectors.append(vectors[start:start + len(reviewer)])
        start += len(reviewer)
    return _score(proposals, paper_vectors, aggregation, top_k)
