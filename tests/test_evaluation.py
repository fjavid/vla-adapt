import unittest

from vla_adapt.evaluation import discounted_return, run_episode


class Env:
    def __init__(self, *, success_at=None, failure_at=None, timeout_at=None):
        self.tick = 0
        self.success_at, self.failure_at, self.timeout_at = success_at, failure_at, timeout_at

    def step(self, command, auto_reset):
        assert not auto_reset
        self.tick += 1
        success = self.tick == self.success_at
        return self.tick, float(success), success or self.tick == self.failure_at, self.tick == self.timeout_at, {'success': success}


class EvaluationTests(unittest.TestCase):
    def test_returns_have_tick_level_discount(self):
        self.assertAlmostEqual(discounted_return([1, 2], 0.9), 2.8)
        self.assertAlmostEqual(discounted_return([0, 0, 1], 0.9), 0.81)

    def test_episode_stops_at_success_failure_deadline_or_cutoff(self):
        cases = [(Env(success_at=2), 3, 3, 'success', False, .9),
                 (Env(failure_at=2), 3, 3, 'failure', False, 0.),
                 (Env(timeout_at=3), 3, 10, 'deadline', False, 0.),
                 (Env(timeout_at=10), 10, 2, 'collection_cutoff', True, 0.)]
        for env, deadline, cutoff, reason, bootstrap, value in cases:
            with self.subTest(reason=reason):
                rows = []
                result, endpoint = run_episode(env, 0, lambda obs: [(0, 0)] * 10,
                    deadline=deadline, cutoff=cutoff, gamma=.9,
                    record_step=lambda row, before, after, *rest: rows.append((row, before, after)))
                self.assertEqual(result['stop_reason'], reason)
                self.assertEqual(result['bootstrap_allowed'], bootstrap)
                self.assertAlmostEqual(result['discounted_return'], value)
                self.assertEqual(result['policy_calls'], 1)
                self.assertEqual(env.tick, len(rows))
                self.assertEqual(endpoint, env.tick)
                self.assertEqual(rows[-1][2], endpoint)
                self.assertEqual(rows[-1][0]['horizon_exhausted'], reason == 'deadline')


if __name__ == '__main__':
    unittest.main()
