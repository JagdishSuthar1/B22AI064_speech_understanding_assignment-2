#!/usr/bin/env python3
"""
TOP-TIER N-GRAM LANGUAGE MODEL

✔ Interpolated N-gram (uni + bi + tri)
✔ Backoff smoothing
✔ Context-aware scoring
✔ Robust tokenization
✔ Log-prob stability
✔ Ready for decoding integration
"""

import math
import logging
import re
from collections import Counter
from typing import List, Tuple
import json

logger = logging.getLogger(__name__)


class NGramLanguageModel:

    def __init__(self, n_max: int = 3):
        self.n_max = n_max

        self.unigrams = Counter()
        self.bigrams = Counter()
        self.trigrams = Counter()

        self.total_tokens = 0
        self.vocab = set()

        # Interpolation weights (sum to 1)
        self.lambda1 = 0.2
        self.lambda2 = 0.3
        self.lambda3 = 0.5

    # --------------------------------------------------
    # 🔥 BETTER TOKENIZATION
    # --------------------------------------------------
    def tokenize(self, text: str) -> List[str]:
        # Preserve Gujarati characters (\u0a80-\u0aff) and Hindi characters (\u0900-\u097f)
        text = text.lower()
        # Keep letters, numbers, spaces, and the Indic unicode ranges
        text = re.sub(r"[^a-z0-9\s\u0a80-\u0aff\u0900-\u097f]", " ", text)
        tokens = text.split()
        return tokens

    # --------------------------------------------------
    # TRAINING
    # --------------------------------------------------
    def train(self, corpus: str):

        tokens = self.tokenize(corpus)

        self.total_tokens = len(tokens)
        self.vocab = set(tokens)

        logger.info(f"Training LM | Tokens: {len(tokens)} | Vocab: {len(self.vocab)}")

        self.unigrams.update(tokens)

        for i in range(len(tokens) - 1):
            self.bigrams[(tokens[i], tokens[i + 1])] += 1

        for i in range(len(tokens) - 2):
            self.trigrams[(tokens[i], tokens[i + 1], tokens[i + 2])] += 1

        logger.info("✅ Training complete")

    # --------------------------------------------------
    # PROBABILITIES
    # --------------------------------------------------
    def unigram_prob(self, w):
        V = len(self.vocab)
        return (self.unigrams[w] + 1) / (self.total_tokens + V)

    def bigram_prob(self, w1, w2):
        V = len(self.vocab)
        return (self.bigrams[(w1, w2)] + 1) / (self.unigrams[w1] + V)

    def trigram_prob(self, w1, w2, w3):
        V = len(self.vocab)
        return (self.trigrams[(w1, w2, w3)] + 1) / (self.bigrams[(w1, w2)] + V)

    # --------------------------------------------------
    # 🔥 INTERPOLATED PROBABILITY
    # --------------------------------------------------
    def interpolated_prob(self, w1, w2, w3):

        p1 = self.unigram_prob(w3)
        p2 = self.bigram_prob(w2, w3)
        p3 = self.trigram_prob(w1, w2, w3)

        return (
            self.lambda1 * p1 +
            self.lambda2 * p2 +
            self.lambda3 * p3
        )

    def interpolated_logprob(self, w1, w2, w3):
        return math.log(self.interpolated_prob(w1, w2, w3) + 1e-10)

    # --------------------------------------------------
    # 🔥 CONTEXT-AWARE SCORING
    # --------------------------------------------------
    def score_sentence(self, sentence: str) -> float:

        tokens = self.tokenize(sentence)

        if len(tokens) < 3:
            return sum(math.log(self.unigram_prob(w) + 1e-10) for w in tokens)

        score = 0.0

        for i in range(len(tokens) - 2):
            score += self.interpolated_logprob(
                tokens[i],
                tokens[i + 1],
                tokens[i + 2]
            )

        return score

    # --------------------------------------------------
    # 🔥 NEXT WORD SCORING (FOR DECODING)
    # --------------------------------------------------
    def get_next_word_scores(self, context: Tuple[str, str]):

        w1, w2 = context
        scores = {}

        for word in self.vocab:
            scores[word] = self.interpolated_logprob(w1, w2, word)

        return scores

    # --------------------------------------------------
    # 🔥 TOKEN BIAS (FOR WHISPER)
    # --------------------------------------------------
    def get_logit_bias(self, tokens: List[str], weight: float = 1.0):

        bias = {}

        for word in tokens:
            prob = self.unigram_prob(word)
            bias[word] = weight * math.log(prob + 1e-10)

        return bias

    # --------------------------------------------------
    # SAVE / LOAD
    # --------------------------------------------------
    def save(self, path):

        data = {
            "unigrams": dict(self.unigrams),
            "bigrams": {str(k): v for k, v in self.bigrams.items()},
            "trigrams": {str(k): v for k, v in self.trigrams.items()},
            "total_tokens": self.total_tokens,
            "vocab": list(self.vocab)
        }

        with open(path, "w") as f:
            json.dump(data, f, indent=2)

        logger.info(f"💾 Saved LM: {path}")

    def load(self, path):

        with open(path, "r") as f:
            data = json.load(f)

        self.unigrams = Counter(data["unigrams"])
        self.bigrams = Counter(eval(k) for k in data["bigrams"])
        self.trigrams = Counter(eval(k) for k in data["trigrams"])
        self.total_tokens = data["total_tokens"]
        self.vocab = set(data["vocab"])

        logger.info(f"📂 Loaded LM: {path}")