"""
Text Analysis Utilities
"""

import re
import string
from collections import Counter


class TextAnalyzer:

    def get_sentiment(self, text: str) -> dict:
        """Simple rule-based sentiment analysis"""
        positive_words = [
            'good', 'great', 'excellent', 'amazing', 'wonderful', 'fantastic',
            'positive', 'success', 'win', 'best', 'love', 'happy', 'joy',
            'benefit', 'improve', 'growth', 'hope', 'support', 'help'
        ]
        negative_words = [
            'bad', 'terrible', 'awful', 'horrible', 'worst', 'hate', 'fail',
            'disaster', 'crisis', 'danger', 'threat', 'problem', 'wrong',
            'corrupt', 'fraud', 'lie', 'fake', 'evil', 'attack', 'kill'
        ]

        words = text.lower().split()
        pos = sum(1 for w in words if w in positive_words)
        neg = sum(1 for w in words if w in negative_words)
        total = pos + neg

        if total == 0:
            polarity = 0
        else:
            polarity = (pos - neg) / total

        if polarity > 0.2:
            label = 'Positive'
        elif polarity < -0.2:
            label = 'Negative'
        else:
            label = 'Neutral'

        return {
            'label': label,
            'polarity': round(polarity, 3),
            'positive_words': pos,
            'negative_words': neg
        }

    def get_readability_score(self, text: str) -> dict:
        """Calculate readability metrics"""
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        words = text.split()
        
        avg_sentence_length = len(words) / max(len(sentences), 1)
        avg_word_length = sum(len(w) for w in words) / max(len(words), 1)

        # Simple Flesch-Kincaid approximation
        if avg_sentence_length > 0:
            fk_score = 206.835 - (1.015 * avg_sentence_length) - (84.6 * avg_word_length / 5)
            fk_score = max(0, min(100, fk_score))
        else:
            fk_score = 50

        if fk_score > 70:
            level = 'Easy'
        elif fk_score > 50:
            level = 'Standard'
        else:
            level = 'Difficult'

        return {
            'score': round(fk_score, 1),
            'level': level,
            'avg_sentence_length': round(avg_sentence_length, 1),
            'avg_word_length': round(avg_word_length, 1),
            'total_words': len(words),
            'total_sentences': len(sentences)
        }

    def extract_features(self, text: str) -> dict:
        """Extract linguistic features"""
        words = text.split()
        caps_words = len(re.findall(r'\b[A-Z]{2,}\b', text))
        exclamations = text.count('!')
        questions = text.count('?')
        urls = len(re.findall(r'http\S+|www\S+', text))

        # Most common words (excluding stopwords)
        stopwords = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to',
                     'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be',
                     'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did',
                     'will', 'would', 'could', 'should', 'may', 'might', 'that',
                     'this', 'these', 'those', 'it', 'its', 'he', 'she', 'they', 'we'}

        clean_words = [w.lower().strip(string.punctuation)
                      for w in words if w.lower().strip(string.punctuation) not in stopwords and len(w) > 2]
        top_words = [word for word, _ in Counter(clean_words).most_common(10)]

        return {
            'word_count': len(words),
            'caps_word_count': caps_words,
            'exclamation_count': exclamations,
            'question_count': questions,
            'url_count': urls,
            'top_keywords': top_words,
            'unique_words': len(set(clean_words)),
            'lexical_diversity': round(len(set(clean_words)) / max(len(clean_words), 1), 3)
        }

    def credibility_indicators(self, text: str) -> dict:
        """Check for credibility indicators"""
        lower = text.lower()

        source_citations = len(re.findall(
            r'according to|cited by|source:|published in|reported by|confirmed by', lower))
        has_statistics = bool(re.search(r'\d+%|\d+ percent|study of \d+', lower))
        has_quotes = bool(re.search(r'"[^"]{10,}"', text))
        has_dates = bool(re.search(r'\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\w*\s+\d{1,2}|\d{4}\b', lower))

        reputable_sources = ['reuters', 'associated press', 'bbc', 'npr', 'cdc', 'who', 'fda',
                             'university', 'journal', 'research institute']
        has_reputable_source = any(src in lower for src in reputable_sources)

        score = (source_citations * 20 +
                 int(has_statistics) * 15 +
                 int(has_quotes) * 15 +
                 int(has_dates) * 10 +
                 int(has_reputable_source) * 20)
        score = min(score, 100)

        return {
            'credibility_score': score,
            'source_citations': source_citations,
            'has_statistics': has_statistics,
            'has_direct_quotes': has_quotes,
            'has_dates': has_dates,
            'references_reputable_source': has_reputable_source
        }
