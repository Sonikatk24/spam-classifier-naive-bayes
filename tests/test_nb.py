import os, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from naive_bayes import NaiveBayes, tokenize
from data_gen import make_dataset


class NBTests(unittest.TestCase):
    def test_tokenize(self):
        self.assertEqual(tokenize("Win FREE cash!!"), ["win", "free", "cash"])

    def test_learns_simple_split(self):
        m = NaiveBayes().fit(["free prize now", "win free cash", "lab meeting today", "class notes tomorrow"],
                             ["spam", "spam", "ham", "ham"])
        self.assertEqual(m.predict_one("free cash prize"), "spam")
        self.assertEqual(m.predict_one("meeting notes"), "ham")

    def test_beats_majority_baseline(self):
        data = make_dataset(600)
        train, test = data[:480], data[480:]
        m = NaiveBayes().fit([t for _, t in train], [l for l, _ in train])
        acc = sum(m.predict_one(t) == l for l, t in test) / len(test)
        majority = max(sum(l == c for l, _ in test) for c in ("spam", "ham")) / len(test)
        self.assertGreater(acc, majority)

    def test_matches_sklearn_when_available(self):
        try:
            from sklearn.feature_extraction.text import CountVectorizer
            from sklearn.naive_bayes import MultinomialNB
        except ImportError:
            self.skipTest("scikit-learn not installed")
        data = make_dataset(600)
        train, test = data[:480], data[480:]
        ours = NaiveBayes().fit([t for _, t in train], [l for l, _ in train])
        vec = CountVectorizer(token_pattern=r"[a-z0-9']+")
        sk = MultinomialNB().fit(vec.fit_transform([t for _, t in train]), [l for l, _ in train])
        sk_pred = sk.predict(vec.transform([t for _, t in test]))
        agree = sum(a == b for a, b in zip(ours.predict([t for _, t in test]), sk_pred)) / len(test)
        self.assertGreaterEqual(agree, 0.98)


if __name__ == "__main__":
    unittest.main()
