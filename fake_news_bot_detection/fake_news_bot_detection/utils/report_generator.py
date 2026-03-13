"""
Report Generator for Dashboard Stats
"""

import random
from datetime import datetime, timedelta


class ReportGenerator:

    def generate_batch_summary(self, results: list) -> dict:
        if not results:
            return {}

        fake_count = sum(1 for r in results if r['prob_fake'] > 50)
        real_count = len(results) - fake_count
        avg_confidence = sum(r['confidence'] for r in results) / len(results)
        high_risk = sum(1 for r in results if r['prob_fake'] > 75)

        return {
            'total_analyzed': len(results),
            'fake_detected': fake_count,
            'real_detected': real_count,
            'high_risk_count': high_risk,
            'avg_confidence': round(avg_confidence, 2),
            'fake_percentage': round(fake_count / len(results) * 100, 1)
        }

    def get_dashboard_stats(self) -> dict:
        """Return demo dashboard statistics"""
        # In production, these would come from a real database
        now = datetime.now()
        daily_trend = []
        for i in range(7):
            day = now - timedelta(days=6 - i)
            daily_trend.append({
                'date': day.strftime('%b %d'),
                'fake': random.randint(20, 80),
                'real': random.randint(40, 120),
                'bots': random.randint(5, 30)
            })

        return {
            'total_analyses': 15234,
            'fake_news_detected': 4821,
            'bots_detected': 1923,
            'accuracy_rate': 94.7,
            'daily_trend': daily_trend,
            'top_fake_topics': [
                {'topic': 'Health/Medical', 'count': 1243},
                {'topic': 'Politics', 'count': 987},
                {'topic': 'Finance', 'count': 654},
                {'topic': 'Science', 'count': 432},
                {'topic': 'Entertainment', 'count': 321}
            ],
            'recent_alerts': [
                {'time': '2 min ago', 'type': 'Fake News', 'severity': 'high',
                 'message': 'High-confidence fake article detected'},
                {'time': '8 min ago', 'type': 'Bot Network', 'severity': 'medium',
                 'message': 'Coordinated bot activity detected'},
                {'time': '15 min ago', 'type': 'URL', 'severity': 'low',
                 'message': 'Suspicious domain flagged'},
            ]
        }
