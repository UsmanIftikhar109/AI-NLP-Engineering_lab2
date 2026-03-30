import numpy as np
import pandas as pd
import re
import matplotlib.pyplot as plt
from collections import defaultdict
import seaborn as sns


def load_dataset(filepath):
    """Load the reviews dataset from CSV."""

    df = pd.read_csv(filepath)
    print(f"Loaded {len(df)} reviews from {filepath}")
    print(f"Columns: {list(df.columns)}")
    return df


def build_freqs(tweets, ys):
    """
    Build frequency dictionary mapping words to their occurrences in positive/negative tweets.

    Args:
        tweets: List of tweet texts
        ys: List of labels (1 for positive, 0 for negative)

    Returns:
        Dictionary where keys are (word, label) tuples and values are counts
    """
    yslist = np.squeeze(ys).tolist()
    freqs = {}

    for y, tweet in zip(yslist, tweets):
        for word in process_tweet(tweet):
            pair = (word, y)
            freqs[pair] = freqs.get(pair, 0) + 1

    return freqs


def process_tweet(tweet):
    """Clean and tokenize a tweet."""
    # Convert to lowercase
    tweet = tweet.lower()

    # Remove URLs
    tweet = re.sub(r'http\S+|www\S+|https\S+', '', tweet)

    # Remove special characters and numbers
    tweet = re.sub(r'[^a-zA-Z\s]', '', tweet)

    # Tokenize
    words = tweet.split()

    return words


def visualize_word_frequencies(freqs, top_n=20):
    """
    Visualize the most frequent words in positive and negative tweets.

    Args:
        freqs: Dictionary from build_freqs()
        top_n: Number of top words to display
    """
    # Separate positive and negative word frequencies
    pos_freqs = {}
    neg_freqs = {}

    for (word, label), count in freqs.items():
        if label == 1:
            pos_freqs[word] = count
        else:
            neg_freqs[word] = count

    # Get top N words for each sentiment
    pos_sorted = sorted(pos_freqs.items(), key=lambda x: x[1], reverse=True)[:top_n]
    neg_sorted = sorted(neg_freqs.items(), key=lambda x: x[1], reverse=True)[:top_n]

    # Create visualization
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Plot positive words
    words_pos = [x[0] for x in pos_sorted]
    counts_pos = [x[1] for x in pos_sorted]
    axes[0].barh(words_pos[::-1], counts_pos[::-1], color='green', alpha=0.7)
    axes[0].set_xlabel('Frequency')
    axes[0].set_title(f'Top {top_n} Words in Positive Tweets')
    axes[0].set_ylabel('Word')

    # Plot negative words
    words_neg = [x[0] for x in neg_sorted]
    counts_neg = [x[1] for x in neg_sorted]
    axes[1].barh(words_neg[::-1], counts_neg[::-1], color='red', alpha=0.7)
    axes[1].set_xlabel('Frequency')
    axes[1].set_title(f'Top {top_n} Words in Negative Tweets')
    axes[1].set_ylabel('Word')

    plt.tight_layout()
    plt.show()


def visualize_sentiment_distribution(ys):
    """
    Visualize the distribution of positive vs negative tweets.

    Args:
        ys: List of labels
    """
    labels, counts = np.unique(ys, return_counts=True)
    colors = ['red', 'green']
    labels_text = ['Negative', 'Positive']

    plt.figure(figsize=(8, 6))
    plt.bar(labels_text, counts, color=colors, alpha=0.7)
    plt.xlabel('Sentiment')
    plt.ylabel('Count')
    plt.title('Sentiment Distribution in Dataset')
    for i, count in enumerate(counts):
        plt.text(i, count + 50, str(count), ha='center', fontsize=12)
    plt.show()


def main():
    print("Building and Visualizing Word Frequencies")
    print("=" * 50)

    # Sample data for demonstration
    sample_tweets = [
        "I love this product! It's amazing and wonderful!",
        "This is the worst experience ever. Terrible!",
        "Great quality and fast shipping. Highly recommend!",
        "Very disappointed. Don't buy this product.",
        "Absolutely fantastic! Best purchase ever!",
        "Horrible quality. Complete waste of money.",
        "Love it! So happy with my purchase!",
        "Hate it! This broke after one use.",
        "Excellent customer service and great product!",
        "Awful experience. Never buying again."
    ]

    # Create labels (1 = positive, 0 = negative)
    sample_labels = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0])

    # Build frequency dictionary
    freqs = build_freqs(sample_tweets, sample_labels)

    print("\nWord Frequency Dictionary (sample):")
    print("-" * 40)
    for i, ((word, label), count) in enumerate(freqs.items()):
        if i < 10:  # Show first 10 entries
            sentiment = "Positive" if label == 1 else "Negative"
            print(f"  '{word}' ({sentiment}): {count}")

    # Visualize word frequencies
    print("\nGenerating visualization...")
    visualize_word_frequencies(freqs, top_n=10)

    # Visualize sentiment distribution
    visualize_sentiment_distribution(sample_labels)

    print("\nDone!")


if __name__ == "__main__":
    main()