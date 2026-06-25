"""T-1: InteractionField and Hotspot tests."""

import pytest
import torch
from molego.core.interaction_field import Hotspot, InteractionField, HotspotType


class TestHotspot:
    def test_default_hotspot(self):
        h = Hotspot()
        assert h.hotspot_id == 0
        assert h.hotspot_type == HotspotType.HYDROPHOBIC
        assert h.interaction_intensity == 0.0

    def test_hotspot_types(self):
        for ht in HotspotType:
            h = Hotspot(hotspot_type=ht)
            assert h.hotspot_type == ht

    def test_to_dict(self):
        h = Hotspot(
            hotspot_id=3,
            hotspot_type=HotspotType.HBOND_DONOR,
            interaction_intensity=0.8,
            h_bond_donor_acceptor="donor",
            residue_info="ALA123",
        )
        d = h.to_dict()
        assert d["hotspot_id"] == 3
        assert d["type"] == "hbond_donor"
        assert d["intensity"] == 0.8
        assert d["residue"] == "ALA123"


class TestInteractionField:
    def test_empty_field(self):
        f = InteractionField()
        assert f.num_hotspots == 0
        assert f.get_top_hotspots() == []

    def test_get_top_hotspots(self):
        f = InteractionField()
        for i in range(5):
            f.hotspots.append(Hotspot(
                hotspot_id=i,
                interaction_intensity=float(i) / 5,
            ))
        top3 = f.get_top_hotspots(3)
        assert len(top3) == 3
        assert top3[0].interaction_intensity >= top3[1].interaction_intensity

    def test_get_hotspots_by_type(self):
        f = InteractionField()
        f.hotspots.append(Hotspot(hotspot_type=HotspotType.HBOND_DONOR))
        f.hotspots.append(Hotspot(hotspot_type=HotspotType.HBOND_ACCEPTOR))
        f.hotspots.append(Hotspot(hotspot_type=HotspotType.HBOND_DONOR))
        donors = f.get_hotspots_by_type(HotspotType.HBOND_DONOR)
        assert len(donors) == 2
