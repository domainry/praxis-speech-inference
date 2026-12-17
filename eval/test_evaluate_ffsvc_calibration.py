import unittest

from evaluate_ffsvc_calibration import compare_enrollment_counts, evaluate, fit_review_interval, select_visits, summarize, to_trials
from evaluate_ffsvc_cross_visit import Clip, Trial
from voice_match import VOICE_DIMENSIONS


def clip(speaker, visit, number, distance=100):
    return Clip(speaker, visit, "PAD", distance, "PAD", number)


class VisitCalibrationTest(unittest.TestCase):
    def test_freezes_people_before_audio_selection_and_excludes_old_and_duplicate_channels(self):
        metadata = {
            "ref": clip("a", "F", "1"),
            "far": clip("b", "F", "1", 300),
            "s": clip("c", "S", "1"),
            "not-in-s": clip("d", "S", "1"),
            "not-in-t": clip("c", "T", "1"),
            "earlier": clip("a", "T", "1"),
            "another-channel": clip("a", "T", "1", 300),
            "new": clip("a", "T", "2", 300),
            "new-copy": clip("a", "T", "2"),
            "stranger": clip("d", "T", "1"),
        }
        references, probes = select_visits(metadata, ["earlier"], metadata)
        self.assertEqual(references, {"a": ["ref"], "b": []})
        self.assertEqual(probes, {"S": {"s"}, "T": {"new", "stranger"}})

    def test_guard_against_uninformative_or_incomplete_calibration(self):
        known = Trial(True, True, .5, .3, 100)
        with self.assertRaisesRegex(ValueError, "scored"):
            fit_review_interval([known, Trial(False, False, None, None, 300)])
        with self.assertRaisesRegex(ValueError, "chance"):
            fit_review_interval([known, Trial(False, False, .6, .3, 300)])
        with self.assertRaisesRegex(ValueError, "correct candidate"):
            fit_review_interval([Trial(True, False, .7, .4, 300), Trial(False, False, .1, .1, 100)])
        with self.assertRaisesRegex(ValueError, "100 cm"):
            summarize({}, {})

    def test_lower_boundary_is_balanced_and_wrong_top_cannot_be_a_candidate(self):
        trials = [Trial(False, False, .1, .05, 100)] * 10 + [
            Trial(False, False, .6, .1, 300),
            Trial(True, True, .5, .3, 100),
            Trial(True, False, .7, .05, 300),
            Trial(True, True, .8, .4, 300),
        ]
        cutoffs = fit_review_interval(trials)
        self.assertAlmostEqual(cutoffs["review_threshold"], .3)
        self.assertGreater(cutoffs["candidate_threshold"], cutoffs["review_threshold"])
        self.assertLess(cutoffs["candidate_threshold"], .5)
        self.assertGreater(cutoffs["minimum_gap"], .1)
        self.assertLess(cutoffs["minimum_gap"], .3)
        self.assertEqual(fit_review_interval(list(reversed(trials))), cutoffs)

    def test_added_enrollments_compare_same_probes_and_keep_thresholds_independent_of_t(self):
        x = [1, 0, 0] + [0] * (VOICE_DIMENSIONS - 3)
        y = [0, 1, 0] + [0] * (VOICE_DIMENSIONS - 3)
        z = [0, 0, 1] + [0] * (VOICE_DIMENSIONS - 3)
        choices = {"a": ["quiet", "short", "best", "failed"], "b": ["b"], "absent": []}
        results = {"quiet": dict(low_level=True, weight=4), "short": dict(low_level=False, weight=1),
                   "best": dict(low_level=False, weight=2), "b": dict(low_level=False, weight=1)}
        vectors = {"quiet": z, "short": z, "best": x, "b": y, "known": x, "stranger": z, "later": z}
        baseline = {"diagnostic_cutoffs": dict(review_threshold=.3, candidate_threshold=.5, minimum_gap=.1)}

        def probe(speaker, status="scored"):
            return dict(speaker=speaker, device="PAD", distance_cm=100, expected_known=speaker in choices, comparison=status)

        baseline["calibration"] = {"probes": {"known": probe("a"), "stranger": probe("c")}}
        baseline["validation"] = {"probes": {"later": probe("d"), "silent": probe("b", "probe_rejected"),
                                             "missing": probe("absent", "enrollment_rejected")}}
        one, two, three, four = compare_enrollment_counts(choices, results, vectors, baseline)
        self.assertEqual(one["selected"], {"a": ["best"], "b": ["b"]})
        self.assertEqual(three["selected"]["a"], ["best", "short", "quiet"])
        self.assertEqual(four["selected"], three["selected"])
        self.assertEqual(one["validation"]["fixed"]["known"], {"total": 1, "quality_rejected": 1})
        self.assertEqual(one["validation"]["fixed"]["unknown"]["rejected"], 1)
        self.assertEqual(two["validation"]["fixed"]["unknown"]["false_candidate"], 1)
        self.assertIsNone(two["fitted_on_s"])
        self.assertIn("chance", two["fit_error"])
        self.assertIsNone(two["validation"]["refitted"])
        vectors["later"] = y
        rerun = compare_enrollment_counts(choices, results, vectors, baseline)
        self.assertEqual(rerun[0]["fitted_on_s"], one["fitted_on_s"])
        self.assertNotEqual(rerun[0]["validation"], one["validation"])

    def test_validation_does_not_tune_thresholds_or_turn_a_missing_registration_into_a_stranger(self):
        references = {"a": ["quiet", "ra"], "b": ["rb"], "absent": []}
        meta = {"quiet": clip("a", "F", "0"), "ra": clip("a", "F", "1"), "rb": clip("b", "F", "1")}
        probes = {"S": set(), "T": set()}
        vectors = {}

        def vector(x, y):
            return [x, y, (1 - x**2 - y**2)**.5] + [0] * (VOICE_DIMENSIONS - 3)

        vectors.update(ra=vector(1, 0), rb=vector(0, 1))
        for visit in probes:
            for distance in (100, 300):
                for speaker in ("a", "b", "c" if visit == "S" else "d", "absent"):
                    name = f"{speaker}-{visit}-{distance}"
                    meta[name] = clip(speaker, visit, str(distance), distance)
                    probes[visit].add(name)
                    vectors[name] = {"a": vector(.8, .1), "b": vector(.1, .9)}.get(speaker, vector(.2, .1))
        results = {name: dict(source_sha256=name, wav_sha256=name, low_level=False, weight=1) for name in meta}
        baseline = evaluate(references, probes, meta, {}, results, vectors)
        vectors["d-T-300"] = vector(.9, .1)
        report = evaluate(references, probes, meta, {}, results, vectors)
        self.assertEqual(report["diagnostic_cutoffs"], baseline["diagnostic_cutoffs"])
        self.assertEqual(report["registration"], {
            "planned": 3, "first_clip_usable": 1, "selected_usable": 2, "recovered_by_later_clip": ["a"],
            "missing": ["absent"], "validation_probes_enabled_by_recovery": 2,
        })
        validation = report["validation"]
        self.assertEqual(validation["totals"]["unknown"], {"total": 2, "false_candidate": 1, "rejected": 1})
        self.assertEqual(validation["missing_enrollment"], 2)
        self.assertEqual(len(to_trials(validation["probes"])), 6)
        results["ra"]["wav_sha256"] = "d-T-300"
        with self.assertRaisesRegex(ValueError, "repeated"):
            evaluate(references, probes, meta, {}, results, vectors)
