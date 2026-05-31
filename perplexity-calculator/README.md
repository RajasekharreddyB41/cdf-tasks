# Perplexity Calculator for Generated Text

A simple Python tool that calculates the **perplexity** of a text sequence
using a bigram language model with Laplace (add-one) smoothing.

Perplexity is a common intrinsic evaluation metric for language models. A
lower perplexity means the model is less "surprised" by the text.

## How it works

1. A bigram model is trained on a small block of public domain text
   (an excerpt from _Pride and Prejudice_ by Jane Austen).
2. Add-one smoothing is applied so no probability is ever zero.
3. Perplexity is computed as the exponential of the average negative
   log-likelihood of the test sequence.

## The formula

Perplexity = exp( -(1/N) \* sum of log P(word_i | word_i-1) )

## Usage

python perplexity_calculator.py "your test sentence here"

If no sentence is given, a default one is used.

## Output

The script prints the perplexity to the console and writes it to
`perplexity_results.txt`.

### Example

python perplexity_calculator.py "It is a truth universally acknowledged that a single man"

Output:
Test sentence: "It is a truth universally acknowledged that a single man"
Perplexity: 39.4486

## Files

- `perplexity_calculator.py` — the calculator
- `perplexity_results.txt` — sample output
