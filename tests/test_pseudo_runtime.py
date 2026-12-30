import unittest
from fractions import Fraction

from chimera1b.pseudo_runtime import (
    BM25Index, BracketMask, CalcError, Interval, PseudoRuntime,
    RingBufferSlots, act_halting, bayesian_update, calculate,
    canonicalize_expression, convert_quantity, date_add,
    expressions_equivalent, interval_eval, moe_route, perceive,
    python_syntax_ok, update_router_biases)


class TestCalculator(unittest.TestCase):
    def test_exact_integer_arithmetic(self):
        self.assertEqual(calculate("2 + 3 * 4"), 14)
        self.assertEqual(calculate("(2 + 3) * 4"), 20)
        self.assertEqual(calculate("7 / 2"), Fraction(7, 2))
        self.assertEqual(calculate("2 ** 64"), 2 ** 64)
        self.assertEqual(calculate("-5 + abs(-3)"), -2)

    def test_functions_and_variables(self):
        self.assertAlmostEqual(float(calculate("sqrt(2)")), 2 ** 0.5)
        self.assertEqual(calculate("x * 2 + 1", {"x": 10}), 21)
        self.assertEqual(calculate("gcd(12, 18)"), 6)

    def test_rejects_unsafe(self):
        for expr in ("__import__('os')", "open('x')", "a.b", "[1,2][0]",
                     "lambda: 1", "1; 2"):
            with self.assertRaises(CalcError, msg=expr):
                calculate(expr)

    def test_division_by_zero(self):
        with self.assertRaises(CalcError):
            calculate("1 / 0")


class TestBM25(unittest.TestCase):
    def setUp(self):
        self.index = BM25Index()
        self.index.add("a", "the quick brown fox jumps over the lazy dog")
        self.index.add("b", "quantum chromodynamics and lattice gauge theory")
        self.index.add("c", "the fox and the hound are friends")

    def test_ranking(self):
        hits = self.index.search("fox")
        self.assertEqual({h.doc_id for h in hits}, {"a", "c"})
        self.assertGreater(hits[0].score, 0)

    def test_rare_term_wins(self):
        hits = self.index.search("quantum lattice")
        self.assertEqual(hits[0].doc_id, "b")

    def test_no_match(self):
        self.assertEqual(self.index.search("zebra"), [])

    def test_remove(self):
        self.index.remove("b")
        self.assertEqual(self.index.search("quantum"), [])
        self.assertEqual(len(self.index), 2)


class TestEGraph(unittest.TestCase):
    def test_identity_laws(self):
        self.assertTrue(expressions_equivalent("(x + 0) * 1", "x"))
        self.assertTrue(expressions_equivalent("x - x", "0"))
        self.assertTrue(expressions_equivalent("-(-x)", "x"))

    def test_commutativity_associativity(self):
        self.assertTrue(expressions_equivalent("a + (b + c)", "(c + a) + b"))
        self.assertTrue(expressions_equivalent("a * b", "b * a"))

    def test_double_and_distribute(self):
        self.assertTrue(expressions_equivalent("x + x", "2 * x"))
        self.assertTrue(expressions_equivalent(
            "a * (b + c)", "a * c + a * b"))

    def test_constant_folding(self):
        self.assertTrue(expressions_equivalent("2 + 3", "5"))
        self.assertEqual(canonicalize_expression("(x + 0) * 1"), "x")

    def test_not_equivalent(self):
        self.assertFalse(expressions_equivalent("x + 1", "x + 2"))
        self.assertFalse(expressions_equivalent("x * y", "x + y"))


class TestInterval(unittest.TestCase):
    def test_arithmetic_sound(self):
        result = interval_eval("x * y + 1",
                               {"x": Interval(1, 2), "y": Interval(-1, 3)})
        self.assertTrue(result.contains(1 * -1 + 1))
        self.assertTrue(result.contains(2 * 3 + 1))
        self.assertEqual((result.lo, result.hi), (-1, 7))

    def test_division_by_zero_interval(self):
        with self.assertRaises(CalcError):
            interval_eval("1 / x", {"x": Interval(-1, 1)})


class TestGrammarMask(unittest.TestCase):
    def test_balanced(self):
        mask = BracketMask()
        mask.feed("def f(x): return [x, {1: (2)}]")
        self.assertTrue(mask.is_balanced())

    def test_allowed_closers_and_completion(self):
        mask = BracketMask()
        mask.feed("foo([1, 2")
        self.assertEqual(mask.allowed_closers(), {"]"})
        self.assertEqual(mask.completion_suffix(), "])")

    def test_strings_ignored(self):
        mask = BracketMask()
        mask.feed("s = '([{'")
        self.assertTrue(mask.is_balanced())

    def test_unbalanced_raises(self):
        mask = BracketMask()
        with self.assertRaises(ValueError):
            mask.feed(")")

    def test_python_syntax(self):
        self.assertTrue(python_syntax_ok("x = 1 + 2")[0])
        self.assertFalse(python_syntax_ok("x = (1 +")[0])


class TestPerception(unittest.TestCase):
    def test_calculation_intent_and_quantities(self):
        p = perceive("Calculate how many meters is 2.5 km + 300 m?")
        self.assertEqual(p.intent, "calculation")
        self.assertIn((2.5, "km"), p.quantities)
        self.assertTrue(p.needs_calculation)

    def test_hard_input_gets_more_loops(self):
        p = perceive("Prove the theorem and derive the integral")
        self.assertGreaterEqual(p.suggested_loops, 24)

    def test_easy_input_gets_eight(self):
        self.assertEqual(perceive("hi there").suggested_loops, 8)

    def test_dates(self):
        p = perceive("What happened on 2026-12-29?")
        self.assertEqual(p.dates, ["2026-12-29"])
        self.assertEqual(date_add("2026-12-29", 3), "2027-01-01")

    def test_unit_conversion(self):
        self.assertEqual(convert_quantity(2.5, "km"), (2500.0, "m"))
        value, base = convert_quantity(1, "gib")
        self.assertEqual((value, base), (1024.0 ** 3, "byte"))


class TestRingBuffer(unittest.TestCase):
    def test_cap_is_fixed(self):
        ring = RingBufferSlots(4, 252, 256)
        self.assertEqual(ring.total_slots, 512)
        for pos in range(100000):
            ring.offer(pos, surprise=float(pos % 97))
        self.assertLessEqual(len(ring.resident_positions()), 512)

    def test_sinks_never_evicted(self):
        ring = RingBufferSlots(4, 8, 8)
        for pos in range(1000):
            ring.offer(pos, surprise=1.0)
        for sink in range(4):
            self.assertTrue(ring.is_resident(sink))

    def test_sliding_window_recency(self):
        ring = RingBufferSlots(2, 8, 4)
        for pos in range(100):
            ring.offer(pos, surprise=0.0)
        self.assertTrue(ring.is_resident(99))
        self.assertFalse(ring.is_resident(50))

    def test_landmark_surprise_admission(self):
        ring = RingBufferSlots(1, 4, 2)
        ring.offer(0, surprise=0.1)
        ring.offer(1, surprise=0.2)
        ring.offer(2, surprise=5.0)    # high surprise: admitted
        ring.offer(3, surprise=0.05)   # low surprise: rejected as landmark
        # position 2 must be resident (landmark or sliding); after sliding
        # moves on it must STILL be resident via its landmark slot
        for pos in range(4, 40):
            ring.offer(pos, surprise=0.01)
        self.assertTrue(ring.is_resident(2))


class TestMoERouting(unittest.TestCase):
    def test_top2_selection(self):
        self.assertEqual(moe_route([0.1, 0.9, 0.5, 0.2],
                                   [0, 0, 0, 0], top_k=2), [1, 2])

    def test_bias_steers_selection(self):
        # expert 0 underloaded -> big bias -> selected despite lower score
        self.assertEqual(moe_route([0.4, 0.9, 0.5], [0.3, 0, 0],
                                   top_k=2), [0, 1])

    def test_bias_update_direction(self):
        biases = update_router_biases([0.0, 0.0], loads=[90, 10],
                                      target_load=50, rate=0.001)
        self.assertLess(biases[0], 0)
        self.assertGreater(biases[1], 0)

    def test_bias_balancing_converges_loads(self):
        # Simulate varied tokens with a fixed popularity skew; the bias
        # controller should spread cumulative load across experts.
        import random
        rng = random.Random(0)
        popularity = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3]
        biases = [0.0] * 8
        cumulative = [0] * 8
        for _ in range(200):
            loads = [0] * 8
            for _ in range(64):
                scores = [p + rng.gauss(0, 0.3) for p in popularity]
                for expert in moe_route(scores, biases, top_k=2):
                    loads[expert] += 1
                    cumulative[expert] += 1
            biases = update_router_biases(biases, loads, target_load=16,
                                          rate=0.01)
        mean = sum(cumulative) / 8
        self.assertLess(max(cumulative), mean * 1.6)
        self.assertGreater(min(cumulative), mean * 0.4)


class TestACT(unittest.TestCase):
    def test_min_passes_floor(self):
        passes, weights, _ = act_halting([1.0] * 32, min_passes=8,
                                         max_passes=32)
        self.assertEqual(passes, 8)
        self.assertAlmostEqual(sum(weights), 1.0)

    def test_hard_input_runs_long(self):
        passes, weights, ponder = act_halting([0.01] * 32, min_passes=8,
                                              max_passes=32)
        self.assertEqual(passes, 32)
        self.assertAlmostEqual(sum(weights), 1.0)
        self.assertGreater(ponder, 8)

    def test_ponder_cost_weighted(self):
        _, _, ponder = act_halting([0.0] * 7 + [1.0], min_passes=8,
                                   max_passes=32)
        self.assertAlmostEqual(ponder, 8.0)


class TestRuntime(unittest.TestCase):
    def setUp(self):
        self.runtime = PseudoRuntime()

    def test_calc_tag(self):
        processed, calls = self.runtime.process_draft(
            "Answer: <calc>6 * 7</calc> done")
        self.assertIn("<tool_result>42</tool_result>", processed)
        self.assertTrue(calls[0].ok)

    def test_solve_linear(self):
        _, calls = self.runtime.process_draft("<solve>2*x + 4 = 10</solve>")
        self.assertEqual(calls[0].result, "x = 3")

    def test_verify_tag(self):
        _, calls = self.runtime.process_draft(
            "<verify>(x + 0) * 1 = x</verify>")
        self.assertTrue(calls[0].ok)
        _, calls = self.runtime.process_draft("<verify>2 + 2 = 5</verify>")
        self.assertFalse(calls[0].ok)

    def test_numeric_claim_checking(self):
        failures = self.runtime.check_numeric_claims(
            "We get 6 * 7 = 41 and also 2 + 2 = 4.")
        self.assertEqual(len(failures), 1)
        self.assertIn("42", failures[0])

    def test_finalize_picks_verified_candidate(self):
        winner, report = self.runtime.finalize(
            ["6 * 7 = 41", "6 * 7 = 42"])
        self.assertIn("42", winner)
        self.assertTrue(report["verified"])
        self.assertEqual(report["winner_index"], 1)

    def test_finalize_reports_unverified(self):
        _, report = self.runtime.finalize(["6 * 7 = 41"])
        self.assertFalse(report["verified"])

    def test_bayesian_update(self):
        # classic: prior 1%, sensitivity 99%, false positive 5%
        posterior = bayesian_update(0.01, 0.99, 0.05)
        self.assertAlmostEqual(posterior, 0.1667, places=3)
        with self.assertRaises(ValueError):
            bayesian_update(1.5, 0.5, 0.5)


if __name__ == "__main__":
    unittest.main()
