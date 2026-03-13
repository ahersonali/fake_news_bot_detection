"""
URL Credibility Checker
"""

import re
from urllib.parse import urlparse


class URLCredibilityChecker:
    """Check URL credibility based on domain reputation"""

    TRUSTED_DOMAINS = {
        'reuters.com': 95, 'apnews.com': 95, 'bbc.com': 92, 'bbc.co.uk': 92,
        'npr.org': 90, 'theguardian.com': 88, 'nytimes.com': 87, 'washingtonpost.com': 87,
        'economist.com': 90, 'nature.com': 95, 'science.org': 95,
        'who.int': 98, 'cdc.gov': 98, 'nih.gov': 97, 'gov': 85,
        'edu': 82, 'wikipedia.org': 70
    }

    SUSPICIOUS_PATTERNS = [
        r'\.xyz$', r'\.info$', r'news-?24', r'breaking-?news',
        r'truth-?news', r'real-?news', r'patriot', r'freedom-?news',
        r'\d{4,}', r'[-_]{3,}'
    ]

    def check(self, url: str) -> dict:
        try:
            parsed = urlparse(url if url.startswith('http') else 'https://' + url)
            domain = parsed.netloc.lower().replace('www.', '')
        except Exception:
            return {'error': 'Invalid URL', 'credibility_score': 0}

        score = 50  # neutral start
        flags = []
        trust_indicators = []

        # Check trusted domains
        for trusted_domain, trust_score in self.TRUSTED_DOMAINS.items():
            if domain.endswith(trusted_domain):
                score = trust_score
                trust_indicators.append(f"Recognized reputable domain: {trusted_domain}")
                break

        # Check suspicious patterns
        for pattern in self.SUSPICIOUS_PATTERNS:
            if re.search(pattern, domain):
                score -= 20
                flags.append(f"Suspicious domain pattern detected: {pattern}")

        # HTTPS check
        if url.startswith('https://'):
            trust_indicators.append("Uses secure HTTPS connection")
            score += 3
        else:
            flags.append("Does not use HTTPS")
            score -= 5

        # Domain age indicators
        if re.search(r'\d{4}', domain):
            flags.append("Domain contains year numbers (common in fake news sites)")
            score -= 10

        # Very long domain
        if len(domain) > 40:
            flags.append("Unusually long domain name")
            score -= 8

        score = max(0, min(100, score))

        if score >= 80:
            rating = 'Highly Credible'
        elif score >= 60:
            rating = 'Generally Credible'
        elif score >= 40:
            rating = 'Uncertain'
        elif score >= 20:
            rating = 'Low Credibility'
        else:
            rating = 'Very Low Credibility'

        return {
            'url': url,
            'domain': domain,
            'credibility_score': score,
            'rating': rating,
            'trust_indicators': trust_indicators,
            'red_flags': flags,
            'recommendation': 'Verify with multiple sources' if score < 70 else 'Generally reliable source'
        }
