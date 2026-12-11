"""Small regression tests; no model training or writes to the original dataset."""

import random
import unittest
from collections import Counter

import numpy as np

from create_group_split import (
    BKTree, exclusion_reasons, make_manifest, overlap_checks,
    residual_scan, stratified_assignment,
)


def sample(path, group="IMG1", pixel="rgb1", **overrides):
    return {
        "ruta_relativa": path, "id_grupo": group, "clase": "fresh", "etiqueta": "0",
        "sha256": pixel, "sha256_rgb": pixel, "origen_resuelto": "True",
        "base_verificada": "base.png", "legible": "True", "alias_anonimo": "False",
        "patron_nombre": "screen_shot_sin_prefijo", **overrides,
    }


class GroupSplitTests(unittest.TestCase):
    def test_class_stratification_and_seed_independence(self):
        groups = {f"F{i:03}": "fresh" for i in range(106)}
        groups.update({f"R{i:03}": "rotten" for i in range(193)})
        random.seed(1)
        first = stratified_assignment(groups)
        random.seed(999)
        self.assertEqual(first, stratified_assignment(dict(reversed(list(groups.items())))))
        self.assertEqual(Counter(first[g] for g in groups if groups[g] == "fresh"),
                         {"train": 74, "val": 16, "test": 16})
        self.assertEqual(Counter(first[g] for g in groups if groups[g] == "rotten"),
                         {"train": 135, "val": 29, "test": 29})

    def test_unknown_origin_quarantines_entire_group(self):
        rows = [sample("a"), sample("b", origen_resuelto="False")]
        groups = {r["ruta_relativa"]: r for r in rows}
        reasons = exclusion_reasons(rows, groups, [], [])
        self.assertIn("origen_o_lectura_no_resueltos", reasons["IMG1"])

    def test_all_cross_base_candidates_quarantine_both_groups(self):
        rows = [sample("a"), sample("b", group="IMG2", pixel="rgb2")]
        groups = {r["ruta_relativa"]: r for r in rows}
        reasons = exclusion_reasons(rows, groups, [{"id_grupo_a": "IMG1", "id_grupo_b": "IMG2"}], [])
        self.assertTrue(reasons["IMG1"])
        self.assertTrue(reasons["IMG2"])

    def test_exact_content_between_groups_is_not_silently_split(self):
        rows = [sample("a"), sample("b", group="IMG2")]
        groups = {r["ruta_relativa"]: r for r in rows}
        reasons = exclusion_reasons(rows, groups, [], [])
        self.assertIn("contenido_exacto_entre_grupos_inconsistentes", reasons["IMG1"])
        self.assertIn("contenido_exacto_entre_grupos_inconsistentes", reasons["IMG2"])

    def test_within_group_visual_candidates_do_not_create_false_quarantine(self):
        rows = [sample("a"), sample("b", pixel="rgb2")]
        groups = {r["ruta_relativa"]: r for r in rows}
        reasons = exclusion_reasons(rows, groups, [{"id_grupo_a": "IMG1", "id_grupo_b": "IMG1"}], [])
        self.assertFalse(reasons["IMG1"])

    def test_geometric_support_quarantines_whole_endpoint_groups(self):
        rows = [sample("a"), sample("b", group="IMG2", pixel="rgb2")]
        groups = {r["ruta_relativa"]: r for r in rows}
        registrations = [{"id_grupo_a": "IMG1", "id_grupo_b": "IMG2",
                          "soporte_geometrico_estricto": "True"}]
        reasons = exclusion_reasons(rows, groups, [], registrations)
        for group in ("IMG1", "IMG2"):
            self.assertIn("soporte_geometrico_entre_bases_pendiente", reasons[group])

    def test_conflicting_class_labels_are_quarantined(self):
        rows = [sample("a"), sample("b", pixel="rgb2", clase="rotten", etiqueta="1")]
        groups = {r["ruta_relativa"]: r for r in rows}
        reasons = exclusion_reasons(rows, groups, [], [])
        self.assertIn("etiquetas_contradictorias", reasons["IMG1"])

    def test_duplicate_canonical_and_variants_stay_in_group(self):
        rows = []
        for i in range(3):
            rows.extend([sample(f"base{i}", group=f"IMG{i}", pixel=f"p{i}"),
                         sample(f"alias{i}", group=f"IMG{i}", pixel=f"p{i}", alias_anonimo="True"),
                         sample(f"variant{i}", group=f"IMG{i}", pixel=f"v{i}", patron_nombre="rotacion")])
        groups = {r["ruta_relativa"]: r for r in rows}
        manifest = make_manifest(rows, exclusion_reasons(rows, groups, [], []))
        self.assertEqual(sum(r["incluir"] == "True" for r in manifest), 6)
        for row in manifest:
            if row["ruta_relativa"].startswith("alias"):
                self.assertEqual(row["incluir"], "False")
                self.assertTrue(row["ruta_canonica"].startswith("base"))
        overlap_checks(manifest)

    def test_rejects_group_and_hash_leakage_even_in_inactive_copies(self):
        rows = [sample("a", nueva_particion="train", incluir="True"),
                sample("b", nueva_particion="test", incluir="False")]
        with self.assertRaises(ValueError):
            overlap_checks(rows)
        rows[1]["id_grupo"] = "IMG2"
        with self.assertRaises(ValueError):
            overlap_checks(rows)

    def test_bk_tree_matches_exhaustive_hamming(self):
        rng = random.Random(42)
        values = [rng.getrandbits(64) for _ in range(100)] + [0, 0, 1, 3, 7]
        tree = BKTree()
        for i, value in enumerate(values):
            tree.add(value, i)
        for query in (0, 7, values[0]):
            got = {i for i, _ in tree.query(query, 6)}
            expected = {i for i, value in enumerate(values) if (value ^ query).bit_count() <= 6}
            self.assertEqual(got, expected)

    def test_residual_visual_scan_detects_cross_partition_match(self):
        gray32 = np.arange(1024, dtype=np.float64).reshape(32, 32) % 255
        gray9 = np.arange(72, dtype=np.float64).reshape(8, 9)
        rows = [sample("a", nueva_particion="train"),
                sample("b", group="IMG2", pixel="rgb2", nueva_particion="test")]
        features = {"rgb1": (gray32, gray9), "rgb2": (gray32.copy(), gray9.copy())}
        candidates = residual_scan(rows, features)
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]["phash_distance"], 0)
        self.assertEqual(candidates[0]["dhash_distance"], 0)


if __name__ == "__main__":
    unittest.main()
