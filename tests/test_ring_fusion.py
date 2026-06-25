"""T-1: RingFusionEngine tests."""

import pytest
from molego.core.ring_fusion import RingFusionEngine, FusionType


class TestRingFusionEngine:
    def test_engine_creation(self):
        engine = RingFusionEngine()
        assert engine is not None

    def test_available_templates(self):
        engine = RingFusionEngine()
        assert "benzene" in engine.templates
        assert "pyridine" in engine.templates

    def test_template_format(self):
        engine = RingFusionEngine()
        for name, template in engine.templates.items():
            assert len(template) >= 2, f"Template {name} too short"
            atom_types, is_aromatic = template[0], template[1]
            assert isinstance(atom_types, list), f"Template {name}: atom_types not list"
            assert len(atom_types) > 0, f"Template {name}: empty atom_types"
            assert isinstance(is_aromatic, bool), f"Template {name}: is_aromatic not bool"

    def test_3tuple_templates_have_fusion_sites(self):
        engine = RingFusionEngine()
        for name, template in engine.templates.items():
            if len(template) >= 3:
                fusion_sites = template[2]
                assert isinstance(fusion_sites, list), f"{name}: fusion_sites not list"
                for site in fusion_sites:
                    assert isinstance(site, tuple) and len(site) == 2, (
                        f"{name}: fusion_site {site} not (int, int) tuple"
                    )
