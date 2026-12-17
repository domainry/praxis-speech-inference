import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from voice_match import VOICE_DIMENSIONS, configured_voice_cohort, cosine_scores, fuse_match_scores, load_cohort_file
from voice_scoring import (
    UtteranceQuality,
    adaptive_s_norm_scores,
    aggregate_contact_scores,
    apply_nap_projection,
    apply_qmf_calibrator,
    cross_lingual_as_norm_scores,
    estimate_pcm_snr_db,
    extract_tta_embedding,
    fit_language_nap,
    fit_qmf_calibrator,
    fuse_model_scores,
    qmf_feature_vector,
)


class VoiceScoringTest(unittest.TestCase):
    def test_adaptive_s_norm_is_symmetric_and_corrects_channel_shift(self):
        rng = np.random.default_rng(7)
        cohort = rng.normal(size=(80, 16))
        gallery = rng.normal(size=(5, 16))
        probe = gallery[2] + 0.1 * rng.normal(size=16)

        result = adaptive_s_norm_scores(probe, gallery, cohort, top_k=20)
        self.assertEqual(result["scores"].shape, (5,))
        self.assertEqual(int(np.argmax(result["scores"])), 2)

        # Symmetry check: AS-Norm(e, t) == AS-Norm(t, e)
        reverse = adaptive_s_norm_scores(gallery[2], probe.reshape(1, -1), cohort, top_k=20)
        self.assertAlmostEqual(float(result["scores"][2]), float(reverse["scores"][0]), places=10)

    def test_adaptive_s_norm_validates_inputs(self):
        cohort = np.eye(4)
        gallery = np.eye(4)[:2]
        probe = np.array([1.0, 0.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            adaptive_s_norm_scores(probe, gallery, cohort, top_k=1)
        with self.assertRaises(ValueError):
            adaptive_s_norm_scores(probe, gallery, cohort[:1], top_k=2)
        with self.assertRaises(ValueError):
            adaptive_s_norm_scores(np.array([1.0, 0.0]), gallery, cohort, top_k=2)

    def test_fuse_model_scores_weights_and_validation(self):
        fused = fuse_model_scores(
            {"m1": [0.2, 0.8], "m2": [0.6, 0.4]},
            weights={"m1": 3.0, "m2": 1.0},
        )
        np.testing.assert_allclose(fused, [0.3, 0.7])
        equal = fuse_model_scores({"m1": [0.2, 0.8], "m2": [0.6, 0.4]})
        np.testing.assert_allclose(equal, [0.4, 0.6])
        with self.assertRaises(ValueError):
            fuse_model_scores({"m1": [0.2], "m2": [0.2, 0.3]})

    def test_aggregate_contact_scores_modes(self):
        scores = [0.4, 0.8, 0.7]
        contacts = ["alice", "alice", "bob"]
        by_max = aggregate_contact_scores(scores, contacts, mode="max")
        self.assertEqual(by_max["top_contact"], "alice")
        self.assertAlmostEqual(by_max["margin"], 0.1)

        by_mean = aggregate_contact_scores(scores, contacts, mode="mean")
        self.assertEqual(by_mean["top_contact"], "bob")
        self.assertAlmostEqual(by_mean["margin"], 0.1)

        by_lse = aggregate_contact_scores(scores, contacts, mode="logsumexp", temperature=0.2)
        self.assertGreater(by_lse["by_contact"]["alice"], by_mean["by_contact"]["alice"])
        self.assertLess(by_lse["by_contact"]["alice"], by_max["by_contact"]["alice"])

    def test_qmf_calibrator_separates_targets_from_impostors(self):
        q_good = UtteranceQuality(duration_s=6.0, snr_db=25.0, pre_norm=14.0)
        q_poor = UtteranceQuality(duration_s=2.2, snr_db=5.0, pre_norm=8.0)
        features = [
            qmf_feature_vector(3.5, q_good, q_good, 0.1, 0.1),
            qmf_feature_vector(3.0, q_good, q_poor, 0.12, 0.11),
            qmf_feature_vector(2.8, q_good, q_good, 0.09, 0.10),
            qmf_feature_vector(0.5, q_good, q_good, 0.1, 0.1),
            qmf_feature_vector(0.2, q_poor, q_poor, 0.15, 0.14),
            qmf_feature_vector(-0.3, q_good, q_poor, 0.11, 0.12),
        ]
        labels = [1, 1, 1, 0, 0, 0]
        calibrator = fit_qmf_calibrator(features, labels, l2=0.5)
        scores = apply_qmf_calibrator(calibrator, features)
        self.assertGreater(min(scores[:3]), max(scores[3:]))

    def test_estimate_pcm_snr_db_distinguishes_clean_from_noisy(self):
        rng = np.random.default_rng(42)
        t = np.arange(32000) / 16000.0
        clean = np.concatenate([
            rng.normal(0, 10, size=8000),
            8000.0 * np.sin(2 * math.pi * 220 * t[:24000]),
        ])
        noisy = rng.normal(0, 3000, size=32000)
        self.assertGreater(estimate_pcm_snr_db(clean), estimate_pcm_snr_db(noisy) + 15.0)

    def test_extract_tta_embedding_splits_long_utterances_and_keeps_short_single(self):
        calls = []

        def fake_extract(pcm):
            calls.append(pcm.size)
            return np.array([1.0, float(pcm.size) / 160000.0, 0.5, 0.25])

        short_pcm = np.zeros(16000 * 3, dtype="<i2")
        vec, norm, count = extract_tta_embedding(short_pcm, fake_extract)
        self.assertEqual(count, 1)
        self.assertAlmostEqual(float(np.linalg.norm(vec)), 1.0, places=6)
        self.assertGreater(norm, 0.0)

        calls.clear()
        long_pcm = np.zeros(16000 * 6, dtype="<i2")
        vec, norm, count = extract_tta_embedding(long_pcm, fake_extract, window_s=3.0, hop_s=1.5, min_tta_s=4.5)
        self.assertEqual(count, 4)  # full + 3 windows (0..3, 1.5..4.5, 3..6)
        self.assertAlmostEqual(float(np.linalg.norm(vec)), 1.0, places=6)

    def test_cohort_loading_and_cosine_scores_with_as_norm(self):
        rng = np.random.default_rng(123)
        raw_cohort = rng.normal(size=(12, VOICE_DIMENSIONS))
        cohort = raw_cohort / np.linalg.norm(raw_cohort, axis=1, keepdims=True)
        raw_refs = rng.normal(size=(3, VOICE_DIMENSIONS))
        refs = raw_refs / np.linalg.norm(raw_refs, axis=1, keepdims=True)
        probe = refs[1] + 0.05 * rng.normal(size=VOICE_DIMENSIONS)
        probe = probe / np.linalg.norm(probe)

        with tempfile.TemporaryDirectory() as tmp:
            npz_path = Path(tmp) / "cohort.npz"
            np.savez(str(npz_path), vectors=cohort.astype(np.float32), model=np.array("m1"), revision=np.array("v1"))
            loaded = load_cohort_file(npz_path, expected_model="m1", expected_revision="v1")
            self.assertEqual(loaded["count"], 12)
            self.assertEqual(len(loaded["sha256"]), 64)

            with self.assertRaises(ValueError):
                load_cohort_file(npz_path, expected_model="m2", expected_revision="v1")

            json_path = Path(tmp) / "cohort.json"
            json_path.write_text(json.dumps({"model": "m1", "revision": "v1", "vectors": cohort.tolist()}), encoding="utf-8")
            loaded_json = load_cohort_file(json_path, expected_model="m1", expected_revision="v1")
            self.assertEqual(loaded_json["count"], 12)

            with patch.dict(os.environ, {"RECORDER_VOICE_COHORT_FILE": str(npz_path), "RECORDER_VOICE_AS_NORM_TOP_K": "6"}, clear=False):
                env_cohort, env_k = configured_voice_cohort(expected_model="m1", expected_revision="v1")
                self.assertEqual(env_k, 6)
                self.assertEqual(env_cohort["count"], 12)

            payload = {"version": 1, "probe": probe.tolist(), "references": refs.tolist()}
            baseline = cosine_scores(payload)
            self.assertNotIn("as_norm_scores", baseline)

            with_server_cohort = cosine_scores(payload, cohort=loaded["matrix"], as_norm_top_k=6)
            self.assertEqual(with_server_cohort["as_norm_top_k"], 6)
            self.assertEqual(with_server_cohort["as_norm_cohort_size"], 12)
            self.assertEqual(int(np.argmax(with_server_cohort["as_norm_scores"])), 1)

            fused = fuse_match_scores({
                "version": 1,
                "model_scores": {"campplus-zh": baseline["scores"], "campplus-zh-en": with_server_cohort["as_norm_scores"]},
                "weights": {"campplus-zh": 0.5, "campplus-zh-en": 0.5},
            })
            self.assertEqual(len(fused["scores"]), 3)

    def test_cross_lingual_nap_removes_zh_en_ja_language_shift(self):
        rng = np.random.default_rng(2026)
        dim = VOICE_DIMENSIONS
        # Construct orthogonal language shift vectors for zh, en, ja.
        zh_shift = np.zeros(dim); zh_shift[0] = 2.0
        en_shift = np.zeros(dim); en_shift[1] = 2.0
        ja_shift = np.zeros(dim); ja_shift[2] = 2.0

        # Build a multilingual cohort (zh, en, ja) with independent speakers.
        cohort_vecs, cohort_langs = [], []
        for lang, shift in (("zh", zh_shift), ("en", en_shift), ("ja", ja_shift)):
            for _ in range(30):
                spk = rng.normal(size=dim)
                spk[:3] = 0.0
                spk = spk / np.linalg.norm(spk)
                v = spk + shift
                cohort_vecs.append(v / np.linalg.norm(v))
                cohort_langs.append(lang)
        cohort = np.stack(cohort_vecs, axis=0)

        # Speaker A enrolls in Chinese; Speaker B enrolls in Japanese.
        spk_a = rng.normal(size=dim); spk_a[:3] = 0.0; spk_a /= np.linalg.norm(spk_a)
        spk_b = rng.normal(size=dim); spk_b[:3] = 0.0; spk_b /= np.linalg.norm(spk_b)
        enroll_a_zh = (spk_a + zh_shift); enroll_a_zh /= np.linalg.norm(enroll_a_zh)
        enroll_b_ja = (spk_b + ja_shift); enroll_b_ja /= np.linalg.norm(enroll_b_ja)
        # Probe is Speaker A speaking Japanese!
        probe_a_ja = (spk_a + ja_shift); probe_a_ja /= np.linalg.norm(probe_a_ja)

        gallery = np.stack([enroll_a_zh, enroll_b_ja], axis=0)
        # Without NAP, the shared Japanese language shift makes Speaker B beat Speaker A!
        raw_scores = gallery @ probe_a_ja
        self.assertEqual(int(np.argmax(raw_scores)), 1)

        # With NAP fitted on the multilingual cohort, Speaker A wins decisively!
        basis = fit_language_nap(cohort, cohort_langs)
        self.assertEqual(basis.shape[0], 2)
        res = cross_lingual_as_norm_scores(probe_a_ja, gallery, cohort, nap_basis=basis, top_k=30)
        self.assertEqual(int(np.argmax(res["scores"])), 0)

        # Verify NPZ cohort with languages automatically fits NAP in load_cohort_file.
        with tempfile.TemporaryDirectory() as tmp:
            npz_path = Path(tmp) / "multilingual-cohort.npz"
            np.savez(
                str(npz_path),
                vectors=cohort.astype(np.float32),
                languages=np.array(cohort_langs),
                model=np.array("m1"),
                revision=np.array("v1"),
            )
            loaded = load_cohort_file(npz_path, expected_model="m1", expected_revision="v1")
            self.assertEqual(loaded["languages"], ["en", "ja", "zh"])
            self.assertIsNotNone(loaded["nap_basis"])
            payload = {"version": 1, "probe": probe_a_ja.tolist(), "references": gallery.tolist()}
            matched = cosine_scores(payload, cohort=loaded["matrix"], as_norm_top_k=30, nap_basis=loaded["nap_basis"])
            self.assertEqual(matched["nap_rank"], 2)
            self.assertEqual(int(np.argmax(matched["as_norm_scores"])), 0)

    def test_dual_384_dim_ensemble_cohort_runs_per_half_nap_and_as_norm(self):
        rng = np.random.default_rng(384)
        half = VOICE_DIMENSIONS
        c1 = rng.normal(size=(24, half)); c1 /= np.linalg.norm(c1, axis=1, keepdims=True)
        c2 = rng.normal(size=(24, half)); c2 /= np.linalg.norm(c2, axis=1, keepdims=True)
        dual_cohort = np.concatenate([c1, c2], axis=1) / math.sqrt(2.0)
        langs = ["zh"] * 8 + ["en"] * 8 + ["ja"] * 8

        r1 = rng.normal(size=(3, half)); r1 /= np.linalg.norm(r1, axis=1, keepdims=True)
        r2 = rng.normal(size=(3, half)); r2 /= np.linalg.norm(r2, axis=1, keepdims=True)
        refs = np.concatenate([r1, r2], axis=1) / math.sqrt(2.0)
        probe = refs[2] + 0.03 * rng.normal(size=half * 2)
        probe /= np.linalg.norm(probe)

        with tempfile.TemporaryDirectory() as tmp:
            npz_path = Path(tmp) / "dual-cohort.npz"
            np.savez(
                str(npz_path),
                vectors=dual_cohort.astype(np.float32),
                languages=np.array(langs),
                model=np.array("verdent/campplus-zh+zh-en-ensemble"),
                revision=np.array("v1.0.0"),
            )
            loaded = load_cohort_file(
                npz_path,
                expected_model="verdent/campplus-zh+zh-en-ensemble",
                expected_revision="v1.0.0",
            )
            self.assertEqual(loaded["matrix"].shape, (24, 384))
            self.assertIsInstance(loaded["nap_basis"], tuple)
            payload = {"version": 1, "probe": probe.tolist(), "references": refs.tolist()}
            matched = cosine_scores(payload, cohort=loaded["matrix"], as_norm_top_k=10, nap_basis=loaded["nap_basis"])
            self.assertEqual(len(matched["as_norm_scores"]), 3)
            self.assertEqual(int(np.argmax(matched["as_norm_scores"])), 2)
            self.assertGreater(matched["nap_rank"], 0)

    def test_resnet293_256_dim_cohort_and_matching(self):
        rng = np.random.default_rng(293)
        cohort = rng.normal(size=(20, 256)); cohort /= np.linalg.norm(cohort, axis=1, keepdims=True)
        refs = rng.normal(size=(3, 256)); refs /= np.linalg.norm(refs, axis=1, keepdims=True)
        probe = refs[0] + 0.04 * rng.normal(size=256); probe /= np.linalg.norm(probe)
        with tempfile.TemporaryDirectory() as tmp:
            npz_path = Path(tmp) / "r293-cohort.npz"
            np.savez(
                str(npz_path),
                vectors=cohort.astype(np.float32),
                model=np.array("Wespeaker/wespeaker-voxceleb-resnet293-LM"),
                revision=np.array("main"),
            )
            loaded = load_cohort_file(
                npz_path,
                expected_model="Wespeaker/wespeaker-voxceleb-resnet293-LM",
                expected_revision="main",
            )
            self.assertEqual(loaded["matrix"].shape, (20, 256))
            matched = cosine_scores(
                {"version": 1, "probe": probe.tolist(), "references": refs.tolist()},
                cohort=loaded["matrix"],
                as_norm_top_k=10,
            )
            self.assertEqual(int(np.argmax(matched["as_norm_scores"])), 0)
            self.assertEqual(int(np.argmax(matched["scores"])), 0)

    def test_session_multi_utterance_pooling_suppresses_noisy_outlier(self):
        rng = np.random.default_rng(99)
        true_spk = rng.normal(size=256); true_spk /= np.linalg.norm(true_spk)
        other_spk = rng.normal(size=256); other_spk /= np.linalg.norm(other_spk)
        # 2 clean/moderate turns + 1 heavily corrupted turn
        p1 = true_spk + 0.02 * rng.normal(size=256); p1 /= np.linalg.norm(p1)
        p2 = true_spk + 0.02 * rng.normal(size=256); p2 /= np.linalg.norm(p2)
        p3_noisy = true_spk + 0.25 * rng.normal(size=256); p3_noisy /= np.linalg.norm(p3_noisy)

        refs = [true_spk.tolist(), other_spk.tolist()]
        single_noisy = cosine_scores({"version": 1, "probe": p3_noisy.tolist(), "references": refs})
        pooled = cosine_scores({"version": 1, "probes": [p1.tolist(), p2.tolist(), p3_noisy.tolist()], "references": refs})
        self.assertGreater(pooled["scores"][0], single_noisy["scores"][0] + 0.3)
        self.assertEqual(int(np.argmax(pooled["scores"])), 0)


if __name__ == "__main__":
    unittest.main()
