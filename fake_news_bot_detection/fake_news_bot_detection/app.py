"""
Fake News & Bot Detection System
Main Flask Application
"""

from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import json
import os
from utils.predictor import FakeNewsPredictor, BotDetector
from utils.analyzer import TextAnalyzer
from utils.report_generator import ReportGenerator

app = Flask(__name__)
CORS(app)

# Initialize components
predictor = FakeNewsPredictor()
bot_detector = BotDetector()
text_analyzer = TextAnalyzer()
report_gen = ReportGenerator()


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/analyze-news', methods=['POST'])
def analyze_news():
    """Analyze text for fake news detection"""
    data = request.get_json()
    text = data.get('text', '')
    title = data.get('title', '')

    if not text:
        return jsonify({'error': 'No text provided'}), 400

    result = predictor.predict_news(title, text)
    sentiment = text_analyzer.get_sentiment(text)
    readability = text_analyzer.get_readability_score(text)
    features = text_analyzer.extract_features(text)
    credibility = text_analyzer.credibility_indicators(text)

    return jsonify({
        'prediction': result['label'],
        'confidence': result['confidence'],
        'probability_fake': result['prob_fake'],
        'probability_real': result['prob_real'],
        'sentiment': sentiment,
        'readability': readability,
        'features': features,
        'credibility_indicators': credibility,
        'explanation': result['explanation']
    })


@app.route('/api/analyze-account', methods=['POST'])
def analyze_account():
    """Analyze social media account for bot detection"""
    data = request.get_json()
    account_data = data.get('account', {})

    if not account_data:
        return jsonify({'error': 'No account data provided'}), 400

    result = bot_detector.predict(account_data)
    risk_factors = bot_detector.get_risk_factors(account_data)

    return jsonify({
        'is_bot': result['is_bot'],
        'bot_probability': result['bot_probability'],
        'confidence': result['confidence'],
        'risk_level': result['risk_level'],
        'risk_factors': risk_factors,
        'explanation': result['explanation']
    })


@app.route('/api/batch-analyze', methods=['POST'])
def batch_analyze():
    """Batch analyze multiple news articles"""
    data = request.get_json()
    articles = data.get('articles', [])

    if not articles:
        return jsonify({'error': 'No articles provided'}), 400

    results = []
    for article in articles[:20]:  # limit to 20
        result = predictor.predict_news(
            article.get('title', ''),
            article.get('text', '')
        )
        results.append({
            'title': article.get('title', 'N/A'),
            'prediction': result['label'],
            'confidence': result['confidence'],
            'prob_fake': result['prob_fake']
        })

    summary = report_gen.generate_batch_summary(results)
    return jsonify({'results': results, 'summary': summary})


@app.route('/api/dashboard-stats', methods=['GET'])
def dashboard_stats():
    """Get dashboard statistics"""
    stats = report_gen.get_dashboard_stats()
    return jsonify(stats)


@app.route('/api/url-check', methods=['POST'])
def check_url():
    """Check URL credibility"""
    from utils.url_checker import URLCredibilityChecker
    data = request.get_json()
    url = data.get('url', '')

    if not url:
        return jsonify({'error': 'No URL provided'}), 400

    checker = URLCredibilityChecker()
    result = checker.check(url)
    return jsonify(result)


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
