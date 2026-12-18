import unittest
from datetime import date, timedelta

from event_impact import TOPICS, evaluate


class EventTests(unittest.TestCase):
    def test_volume_and_available_daily_tests_are_separate(self):
        event = date(2020, 12, 11)

        def row(n, rate):
            return {"review_count": n, "complaint_rate": rate,
                    **{f"rate_{topic}": rate for topic in TOPICS[1:]}}

        days = {event: row(100, 1), event - timedelta(days=8): row(100, 1),
                event - timedelta(days=1): row(30, 0), event + timedelta(days=1): row(30, 1)}
        sparse = evaluate(578080, event, days)
        self.assertEqual((sparse["before_reviews"], sparse["after_reviews"]), (30, 30))
        self.assertFalse(sparse["insufficient"])
        self.assertFalse(sparse["testable"])
        self.assertIsNone(sparse["p_overall"])

        for offset, rate in [(-7, 0), (-1, 1/15), (1, 14/15), (7, 1)]:
            days[event + timedelta(days=offset)] = row(15, rate)
        self.assertTrue(evaluate(578080, event, days)["flagged"])
        days[event - timedelta(days=7)] = row(14, 0)
        below = evaluate(578080, event, days)
        self.assertTrue(below["insufficient"])
        self.assertFalse(below["testable"])
        self.assertFalse(below["flagged"])
