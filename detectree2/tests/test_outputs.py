import unittest

import geopandas as gpd
from shapely.geometry import Polygon, box

from detectree2.models.outputs import clean_crowns


def _chain():
    """Three crowns in a chain: A-B and B-C overlap above 0.5 IoU, A-C do not."""
    geoms = [box(0, 0, 10, 10), box(2, 0, 12, 10), box(4.5, 0, 14.5, 10)]
    return gpd.GeoDataFrame({"Confidence_score": [0.9, 0.8, 0.7]}, geometry=geoms, crs="EPSG:32650")


class TestCleanCrowns(unittest.TestCase):

    def _clean(self, crowns, **kwargs):
        return clean_crowns(crowns, iou_threshold=0.5, confidence=0.2, containment_threshold=None, verbose=False,
                            **kwargs)

    def test_union_find_removes_transitive_cluster(self):
        out = self._clean(_chain())
        self.assertEqual(sorted(out["Confidence_score"]), [0.9])

    def test_nms_keeps_crowns_without_direct_conflict(self):
        out = self._clean(_chain(), method="nms")
        self.assertEqual(sorted(out["Confidence_score"]), [0.7, 0.9])

    def test_invalid_geometry_is_repaired(self):
        bowtie = Polygon([(0, 0), (10, 10), (10, 0), (0, 10)])
        crowns = gpd.GeoDataFrame({"Confidence_score": [0.9, 0.8]},
                                  geometry=[bowtie, box(50, 50, 60, 60)],
                                  crs="EPSG:32650")
        self.assertEqual(len(self._clean(crowns)), 2)

    def test_empty_input(self):
        self.assertEqual(len(self._clean(_chain().iloc[0:0])), 0)

    def test_unknown_method(self):
        with self.assertRaises(ValueError):
            self._clean(_chain(), method="other")
