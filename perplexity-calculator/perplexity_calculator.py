"""
perplexity_calculator.py

Calculates the perplexity of a user-provided text sequence using a
bigram language model with Laplace (add-one) smoothing.

The model is trained on a small block of public domain text embedded
below (an excerpt from Jane Austen's "Pride and Prejudice", which is
in the public domain).

Usage:
    python perplexity_calculator.py "your test sentence here"

If no sentence is provided, a default test sentence is used.
"""

import sys
import math
from collections import defaultdict


# ----- Training corpus (public domain text) -----
TRAINING_TEXT = """
It is a truth universally acknowledged, that a single man in possession
of a good fortune, must be in want of a wife. However little known the
feelings or views of such a man may be on his first entering a
neighbourhood, this truth is so well fixed in the minds of the
surrounding families, that he is considered the rightful property of
some one or other of their daughters. My dear Mr Bennet, said his lady
to him one day, have you heard that Netherfield Park is let at last?
"""


def tokenize(text):
    """Lowercase the text and split it into word tokens."""
    return text.lower().split()


def build_bigram_model(tokens):
    """
    Build bigram and unigram counts from a list of tokens.
    Returns the counts plus the vocabulary size, which we need
    for Laplace smoothing.
    """
    bigram_counts = defaultdict(int)
    unigram_counts = defaultdict(int)

    for i in range(len(tokens) - 1):
        first = tokens[i]
        second = tokens[i + 1]
        bigram_counts[(first, second)] += 1
        unigram_counts[first] += 1

    # Count the final token for the unigram totals too.
    if tokens:
        unigram_counts[tokens[-1]] += 1

    vocab_size = len(unigram_counts)
    return bigram_counts, unigram_counts, vocab_size


def bigram_probability(first, second, bigram_counts, unigram_counts, vocab_size):
    """
    Probability of `second` following `first`, with add-one smoothing
    so we never return zero (which would break the log calculation).

    P(second | first) = (count(first, second) + 1) / (count(first) + V)
    """
    numerator = bigram_counts[(first, second)] + 1
    denominator = unigram_counts[first] + vocab_size
    return numerator / denominator


def calculate_perplexity(test_tokens, bigram_counts, unigram_counts, vocab_size):
    """
    Perplexity = exp( -(1/N) * sum of log P(word_i | word_i-1) )

    Lower perplexity means the model is less "surprised" by the text.
    """
    if len(test_tokens) < 2:
        raise ValueError("Test sentence must contain at least two words.")

    log_prob_sum = 0.0
    num_bigrams = 0

    for i in range(len(test_tokens) - 1):
        first = test_tokens[i]
        second = test_tokens[i + 1]
        prob = bigram_probability(
            first, second, bigram_counts, unigram_counts, vocab_size
        )
        log_prob_sum += math.log(prob)
        num_bigrams += 1

    average_log_prob = log_prob_sum / num_bigrams
    perplexity = math.exp(-average_log_prob)
    return perplexity


def main():
    # Get the test sentence from the command line, or use a default.
    if len(sys.argv) > 1:
        test_sentence = sys.argv[1]
    else:
        test_sentence = "It is a truth universally acknowledged"
        print("No sentence provided. Using default test sentence.")

    # Train the model.
    train_tokens = tokenize(TRAINING_TEXT)
    bigram_counts, unigram_counts, vocab_size = build_bigram_model(train_tokens)

    # Score the user's sentence.
    test_tokens = tokenize(test_sentence)
    perplexity = calculate_perplexity(
        test_tokens, bigram_counts, unigram_counts, vocab_size
    )

    # Report.
    result_line = (
        f'Test sentence: "{test_sentence}"\n'
        f"Perplexity: {perplexity:.4f}\n"
    )
    print(result_line)

    # Write results to file (satisfies the deliverable requirement).
    with open("perplexity_results.txt", "w", encoding="utf-8") as f:
        f.write(result_line)

    print("Results written to perplexity_results.txt")


if __name__ == "__main__":
    main()