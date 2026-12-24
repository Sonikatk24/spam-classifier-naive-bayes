"""Multinomial Naive Bayes text classifier written from scratch (Laplace smoothing)."""
import math
import re
from collections import Counter, defaultdict

TOKEN = re.compile(r"[a-z0-9']+")


def tokenize(text):
    return TOKEN.findall(text.lower())


class NaiveBayes:
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.class_counts = Counter()
        self.word_counts = defaultdict(Counter)
        self.vocab = set()

    def fit(self, texts, labels):
        for text, label in zip(texts, labels):
            self.class_counts[label] += 1
            for w in tokenize(text):
                self.word_counts[label][w] += 1
                self.vocab.add(w)
        self.total_words = {c: sum(self.word_counts[c].values()) for c in self.class_counts}
        return self

    def _log_prob(self, tokens, label):
        n_docs = sum(self.class_counts.values())
        lp = math.log(self.class_counts[label] / n_docs)
        denom = self.total_words[label] + self.alpha * len(self.vocab)
        for w in tokens:
            if w in self.vocab:  # unseen words are ignored
                lp += math.log((self.word_counts[label][w] + self.alpha) / denom)
        return lp

    def predict_one(self, text):
        tokens = tokenize(text)
        return max(self.class_counts, key=lambda c: self._log_prob(tokens, c))

    def predict(self, texts):
        return [self.predict_one(t) for t in texts]

    def top_words(self, label, other, k=8, min_count=5):
        """Words most indicative of `label` vs `other` (log-probability ratio)."""
        da = self.total_words[label] + self.alpha * len(self.vocab)
        db = self.total_words[other] + self.alpha * len(self.vocab)
        scored = []
        for w in self.vocab:
            if self.word_counts[label][w] + self.word_counts[other][w] < min_count:
                continue
            ratio = math.log((self.word_counts[label][w] + self.alpha) / da) - \
                    math.log((self.word_counts[other][w] + self.alpha) / db)
            scored.append((round(ratio, 2), w))
        return sorted(scored, reverse=True)[:k]
