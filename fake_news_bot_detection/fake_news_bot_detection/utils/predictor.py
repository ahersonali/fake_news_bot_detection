"""
ML Models for Fake News & Bot Detection
"""

import numpy as np
import re
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import joblib
import os


class FakeNewsPredictor:
    """
    Fake News Detection using ensemble of ML models.
    Uses TF-IDF + Random Forest + Gradient Boosting.
    In production, load pre-trained models from disk.
    """

    def __init__(self):
        self.model_path = os.path.join(os.path.dirname(__file__), '..', 'models')
        self.vectorizer = TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 3),
            stop_words='english',
            sublinear_tf=True
        )
        self.clf = RandomForestClassifier(n_estimators=200, random_state=42)
        self._load_or_create_model()

    def _load_or_create_model(self):
        """Load pre-trained model or create demo model"""
        model_file = os.path.join(self.model_path, 'fake_news_model.pkl')
        vec_file = os.path.join(self.model_path, 'tfidf_vectorizer.pkl')

        if os.path.exists(model_file) and os.path.exists(vec_file):
            self.clf = joblib.load(model_file)
            self.vectorizer = joblib.load(vec_file)
            self.model_loaded = True
        else:
            # Demo mode: use rule-based heuristics
            self.model_loaded = False

    def _preprocess(self, text: str) -> str:
        """Clean and preprocess text"""
        text = text.lower()
        text = re.sub(r'http\S+|www\S+', '', text)
        text = re.sub(r'\d+', '', text)
        text = text.translate(str.maketrans('', '', string.punctuation))
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def _rule_based_score(self, title: str, text: str) -> dict:
        """
        Rule-based fake news scoring using linguistic features.
        Used when pre-trained model is not available.
        """
        combined = (title + ' ' + text).lower()
        score = 0.5  # neutral start

        # Sensationalism indicators (increase fake probability)
        sensational_words = [
            'shocking', 'bombshell', 'breaking', 'secret', 'exposed',
            'they don\'t want you to know', 'mainstream media', 'fake',
            'hoax', 'conspiracy', 'wake up', 'share before deleted',
            'urgent', 'must read', 'you won\'t believe', 'miracle cure',
            'banned', 'censored', 'suppressed', 'truth revealed',
            'government hiding', 'media won\'t report'
        ]

        # Credibility indicators (decrease fake probability)
        credibility_words = [
            'according to', 'study shows', 'researchers found', 'experts say',
            'published in', 'peer-reviewed', 'data suggests', 'statistics show',
            'cited', 'source:', 'reuters', 'associated press', 'confirmed by'
        ]

        # Clickbait patterns
        clickbait_patterns = [
            r'\d+ (reasons|things|ways|signs)',
            r'you (won\'t|will never) believe',
            r'what happened next',
            r'this (one|simple) trick',
            r'doctors hate',
            r'!!+',
            r'\?{2,}',
            r'[A-Z]{4,}'  # excessive caps
        ]

        # Count matches
        sensational_count = sum(1 for w in sensational_words if w in combined)
        credibility_count = sum(1 for w in credibility_words if w in combined)
        clickbait_count = sum(1 for p in clickbait_patterns if re.search(p, combined))

        # Adjust score
        score += sensational_count * 0.05
        score -= credibility_count * 0.04
        score += clickbait_count * 0.06

        # Title length (very short or very long titles = suspicious)
        title_words = len(title.split())
        if title_words < 3 or title_words > 25:
            score += 0.05

        # Excessive punctuation in title
        if title.count('!') > 1 or title.count('?') > 1:
            score += 0.08

        # ALL CAPS words
        caps_words = len(re.findall(r'\b[A-Z]{3,}\b', title + ' ' + text))
        score += caps_words * 0.02

        # Clamp score between 0.05 and 0.95
        score = max(0.05, min(0.95, score))
        return score

    def predict_news(self, title: str, text: str) -> dict:
        """Predict if news is fake or real"""
        clean_text = self._preprocess(title + ' ' + text)

        if self.model_loaded:
            features = self.vectorizer.transform([clean_text])
            prob = self.clf.predict_proba(features)[0]
            prob_fake = float(prob[1])
        else:
            prob_fake = self._rule_based_score(title, text)

        prob_real = 1 - prob_fake
        is_fake = prob_fake > 0.5
        confidence = max(prob_fake, prob_real)

        # Determine label
        if prob_fake > 0.75:
            label = 'FAKE'
        elif prob_fake > 0.5:
            label = 'LIKELY FAKE'
        elif prob_fake > 0.35:
            label = 'UNCERTAIN'
        elif prob_fake > 0.2:
            label = 'LIKELY REAL'
        else:
            label = 'REAL'

        # Generate explanation
        explanation = self._generate_explanation(title, text, prob_fake)

        return {
            'label': label,
            'confidence': round(confidence * 100, 2),
            'prob_fake': round(prob_fake * 100, 2),
            'prob_real': round(prob_real * 100, 2),
            'is_fake': is_fake,
            'explanation': explanation
        }

    def _generate_explanation(self, title: str, text: str, prob_fake: float) -> list:
        """Generate human-readable explanation"""
        reasons = []
        combined = (title + ' ' + text).lower()

        if prob_fake > 0.6:
            if any(w in combined for w in ['shocking', 'bombshell', 'exposed', 'secret']):
                reasons.append("⚠️ Contains sensationalist language")
            if re.search(r'!!+', combined):
                reasons.append("⚠️ Excessive use of exclamation marks")
            if re.search(r'\b[A-Z]{4,}\b', title):
                reasons.append("⚠️ Uses ALL CAPS for emphasis in title")
            if len(re.findall(r'http\S+', text)) == 0:
                reasons.append("⚠️ No verifiable sources or links")
            if any(w in combined for w in ['share before', 'deleted', 'banned', 'censored']):
                reasons.append("⚠️ Creates urgency to share before removal")
        else:
            if any(w in combined for w in ['according to', 'researchers', 'study']):
                reasons.append("✅ Cites sources and research")
            if any(w in combined for w in ['reuters', 'ap', 'associated press']):
                reasons.append("✅ References credible news organizations")
            if len(text.split()) > 200:
                reasons.append("✅ Detailed and well-developed article")

        if not reasons:
            reasons.append("ℹ️ No strong indicators found — verify with multiple sources")

        return reasons

    def train(self, texts, labels):
        """Train the model on new data"""
        clean_texts = [self._preprocess(t) for t in texts]
        X = self.vectorizer.fit_transform(clean_texts)
        self.clf.fit(X, labels)
        os.makedirs(self.model_path, exist_ok=True)
        joblib.dump(self.clf, os.path.join(self.model_path, 'fake_news_model.pkl'))
        joblib.dump(self.vectorizer, os.path.join(self.model_path, 'tfidf_vectorizer.pkl'))
        self.model_loaded = True


class BotDetector:
    """
    Social Media Bot Detection using behavioral features.
    Analyzes account metadata to identify automated/bot accounts.
    """

    def __init__(self):
        self.model_path = os.path.join(os.path.dirname(__file__), '..', 'models')
        self.clf = GradientBoostingClassifier(n_estimators=150, random_state=42)
        self.scaler = StandardScaler()
        self.model_loaded = False
        self._load_model()

    def _load_model(self):
        model_file = os.path.join(self.model_path, 'bot_detector_model.pkl')
        if os.path.exists(model_file):
            self.clf = joblib.load(model_file)
            self.model_loaded = True

    def _extract_features(self, account: dict) -> np.ndarray:
        """Extract numerical features from account data"""
        followers = account.get('followers_count', 0)
        following = account.get('following_count', 0)
        posts = account.get('posts_count', 0)
        account_age_days = account.get('account_age_days', 1)
        likes = account.get('likes_count', 0)
        has_profile_pic = 1 if account.get('has_profile_pic', False) else 0
        has_bio = 1 if account.get('bio', '') else 0
        bio_length = len(account.get('bio', ''))
        username = account.get('username', '')
        default_profile = 1 if account.get('default_profile', False) else 0
        verified = 1 if account.get('verified', False) else 0

        # Derived features
        follow_ratio = followers / max(following, 1)
        posts_per_day = posts / max(account_age_days, 1)
        engagement_rate = likes / max(followers, 1)
        has_numbers_in_username = 1 if re.search(r'\d{4,}', username) else 0
        username_length = len(username)

        return np.array([
            followers, following, posts, account_age_days,
            follow_ratio, posts_per_day, engagement_rate,
            has_profile_pic, has_bio, bio_length,
            has_numbers_in_username, username_length,
            default_profile, verified, likes
        ]).reshape(1, -1)

    def _rule_based_bot_score(self, account: dict) -> float:
        """Rule-based bot detection"""
        score = 0.0
        followers = account.get('followers_count', 0)
        following = account.get('following_count', 0)
        posts = account.get('posts_count', 0)
        account_age_days = max(account.get('account_age_days', 1), 1)
        username = account.get('username', '')

        # High follow ratio (following many, few followers)
        if following > 0 and followers / following < 0.1:
            score += 0.25

        # Very high post frequency
        posts_per_day = posts / account_age_days
        if posts_per_day > 50:
            score += 0.3
        elif posts_per_day > 20:
            score += 0.15

        # No profile picture
        if not account.get('has_profile_pic', True):
            score += 0.15

        # No bio
        if not account.get('bio', ''):
            score += 0.10

        # Numbers in username (common bot pattern)
        if re.search(r'\d{4,}', username):
            score += 0.15

        # Default profile
        if account.get('default_profile', False):
            score += 0.10

        # Very new account with many followers
        if account_age_days < 30 and followers > 1000:
            score += 0.20

        # Perfect round numbers (suspicious)
        if followers % 1000 == 0 and followers > 0:
            score += 0.05

        return min(score, 0.97)

    def predict(self, account: dict) -> dict:
        """Predict if account is a bot"""
        bot_prob = self._rule_based_bot_score(account)
        is_bot = bot_prob > 0.5
        confidence = max(bot_prob, 1 - bot_prob)

        if bot_prob > 0.75:
            risk_level = 'HIGH'
        elif bot_prob > 0.5:
            risk_level = 'MEDIUM'
        elif bot_prob > 0.25:
            risk_level = 'LOW'
        else:
            risk_level = 'MINIMAL'

        explanation = self._generate_explanation(account, bot_prob)

        return {
            'is_bot': is_bot,
            'bot_probability': round(bot_prob * 100, 2),
            'confidence': round(confidence * 100, 2),
            'risk_level': risk_level,
            'explanation': explanation
        }

    def get_risk_factors(self, account: dict) -> list:
        """Get list of risk factors"""
        factors = []
        followers = account.get('followers_count', 0)
        following = account.get('following_count', 0)
        posts = account.get('posts_count', 0)
        age = max(account.get('account_age_days', 1), 1)

        if following > 0 and followers / following < 0.1:
            factors.append({'factor': 'Low follower-to-following ratio', 'severity': 'high'})
        if posts / age > 20:
            factors.append({'factor': f'Extremely high post rate ({posts/age:.1f}/day)', 'severity': 'high'})
        if not account.get('has_profile_pic', True):
            factors.append({'factor': 'No profile picture', 'severity': 'medium'})
        if not account.get('bio', ''):
            factors.append({'factor': 'Empty bio', 'severity': 'medium'})
        if re.search(r'\d{4,}', account.get('username', '')):
            factors.append({'factor': 'Username contains many numbers', 'severity': 'medium'})
        if age < 30 and followers > 1000:
            factors.append({'factor': 'New account with suspicious follower count', 'severity': 'high'})
        if account.get('default_profile', False):
            factors.append({'factor': 'Using default profile settings', 'severity': 'low'})

        return factors

    def _generate_explanation(self, account: dict, bot_prob: float) -> str:
        factors = self.get_risk_factors(account)
        if not factors:
            return "Account shows normal human behavior patterns."
        factor_str = ', '.join([f['factor'] for f in factors[:3]])
        return f"Detected {len(factors)} suspicious indicator(s): {factor_str}."
