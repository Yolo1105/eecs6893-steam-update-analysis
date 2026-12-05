from collections import namedtuple
import unittest

from replay import check_reviews, measure


class ReplayTests(unittest.TestCase):
    def test_review_parity_rejects_changes_even_when_daily_totals_match(self):
        Saved = namedtuple("Saved", "appid review_id created_us recommended review_date offset batch_id")
        saved = [Saved(10, "a", 100, True, "1970-01-01", 0, 0),
                 Saved(10, "b", 101, False, "1970-01-01", 1, 1)]
        source = [r[:5] for r in saved]
        check_reviews(source, saved)
        swapped = [r._replace(recommended=not r.recommended) for r in saved]
        for bad in (saved[:1], swapped, [saved[0], saved[1]._replace(created_us=100)]):
            with self.assertRaises(ValueError):
                check_reviews(source, bad)

    def test_p95_weights_reviews_by_their_own_batch_receipt(self):
        timings = [(i, 0, i * 1_000_000, 1_000_000_000) for i in range(19)]
        timings.append((19, 1, 19_000_000, 2_000_000_000))
        self.assertEqual(measure(timings),
                         {"elapsed_seconds": 2.0, "reviews_per_second": 10.0, "p95_latency_ms": 1000.0})


if __name__ == "__main__":
    unittest.main()
