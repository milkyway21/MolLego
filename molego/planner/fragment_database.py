"""
碎片词汇数据库 — 完整药物化学碎片覆盖。

分类体系：
1. BRICS 标准碎片（BRICS decomposition 标准断键位点）
2. HBD/HBA 碎片（氢键供受体）
3. 疏水碎片（alkyl / aromatic hydrophobe）
4. 芳香环模块（phenyl, heteroaromatic）
5. 极性基团（carboxyl, sulfonamide, amide, ester, urea）
6. 药效团碎片（Pharmacophore fragments — 空间功能模式）
7. 环系统 / 核心积木（单环、稠环、螺环/桥环、杂环库）
8. 连接基团（Linker fragments）
9. 化学操作相关碎片（Chemical action mapped）
"""

from ..core.fragment_token import FragmentToken, ChemicalAction


# ─────────────────────────────────────────────────────────────
# 1. BRICS 标准碎片
#    基于 BRICS (Breaking of Retrosynthetically Interesting Chemical Substructures)
#    标准断键规则，保留药效团特征的碎片
# ─────────────────────────────────────────────────────────────

BRICS_FRAGMENTS = [
    # --- 芳香环 ---
    FragmentToken(name="brics_benzene", smiles="c1ccccc1", h_bond_type="none",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=1.0,
                  interaction_matching_types=["hydrophobic", "pi_stacking"],
                  pharmacophore={"aromatic": True, "hydrophobic": True}),
    FragmentToken(name="brics_pyridine", smiles="c1ccncc1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.9,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    FragmentToken(name="brics_pyrimidine", smiles="c1ccncn1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.8,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    FragmentToken(name="brics_pyridazine", smiles="c1ccnnc1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.6,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    FragmentToken(name="brics_pyrazine", smiles="c1cnccn1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.6,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    FragmentToken(name="brics_thiophene", smiles="c1ccsc1", h_bond_type="none",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.7,
                  interaction_matching_types=["hydrophobic", "pi_stacking"],
                  pharmacophore={"aromatic": True}),
    FragmentToken(name="brics_furan", smiles="c1ccoc1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.6,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    FragmentToken(name="brics_pyrrole", smiles="c1cc[nH]c1", h_bond_type="donor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.7,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "donor": True}),
    FragmentToken(name="brics_imidazole", smiles="c1cnc[nH]1", h_bond_type="both",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.8,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "donor": True, "acceptor": True}),
    FragmentToken(name="brics_thiazole", smiles="c1cscn1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.7,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    FragmentToken(name="brics_oxazole", smiles="c1cocn1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.6,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    FragmentToken(name="brics_isoxazole", smiles="c1conc1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.6,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    FragmentToken(name="brics_triazole_1_2_3", smiles="c1cn[nH]n1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.7,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    FragmentToken(name="brics_triazole_1_2_4", smiles="c1nc[nH]n1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.7,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    FragmentToken(name="brics_tetrazole", smiles="c1nnn[nH]1", h_bond_type="both",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.6,
                  interaction_matching_types=["hydrogen_bond", "ionic"],
                  pharmacophore={"aromatic": True, "donor": True, "acceptor": True, "negative_ionizable": True}),

    # --- 非芳香 BRICS 碎片 ---
    FragmentToken(name="brics_cyclohexane", smiles="C1CCCCC1", h_bond_type="none",
                  chemical_action_type=ChemicalAction.CLOSE_RING,
                  random_sampling_weight=0.7,
                  interaction_matching_types=["hydrophobic"],
                  pharmacophore={"hydrophobic": True}),
    FragmentToken(name="brics_cyclopentane", smiles="C1CCCC1", h_bond_type="none",
                  chemical_action_type=ChemicalAction.CLOSE_RING,
                  random_sampling_weight=0.6,
                  interaction_matching_types=["hydrophobic"],
                  pharmacophore={"hydrophobic": True}),
    FragmentToken(name="brics_piperidine", smiles="C1CCNCC1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.CLOSE_RING,
                  random_sampling_weight=0.8,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"acceptor": True, "positive_ionizable": True}),
    FragmentToken(name="brics_piperazine", smiles="C1CNCCN1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.CLOSE_RING,
                  random_sampling_weight=0.8,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"acceptor": True, "positive_ionizable": True}),
    FragmentToken(name="brics_morpholine", smiles="C1COCCN1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.CLOSE_RING,
                  random_sampling_weight=0.7,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"acceptor": True}),
    FragmentToken(name="brics_pyrrolidine", smiles="C1CCNC1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.CLOSE_RING,
                  random_sampling_weight=0.7,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"acceptor": True, "positive_ionizable": True}),
    FragmentToken(name="brics_thiomorpholine", smiles="C1CSCCN1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.CLOSE_RING,
                  random_sampling_weight=0.5,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"acceptor": True}),
    FragmentToken(name="brics_azetidine", smiles="C1CNC1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.CLOSE_RING,
                  random_sampling_weight=0.5,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"acceptor": True, "positive_ionizable": True}),
    FragmentToken(name="brics_oxetane", smiles="C1COC1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.CLOSE_RING,
                  random_sampling_weight=0.5,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"acceptor": True}),

    # --- BRICS 连接片段（BRICS 分解产出的高频断键位点碎片） ---
    FragmentToken(name="brics_ether_link", smiles="O", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.EXTEND_LINKER,
                  random_sampling_weight=1.0,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"acceptor": True}),
    FragmentToken(name="brics_amine_link", smiles="N", h_bond_type="donor",
                  chemical_action_type=ChemicalAction.EXTEND_LINKER,
                  random_sampling_weight=1.0,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"donor": True, "positive_ionizable": True}),
    FragmentToken(name="brics_ester_link", smiles="C(=O)O", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.FORM_AMIDE,
                  random_sampling_weight=0.9,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"acceptor": True}),
    FragmentToken(name="brics_amide_link", smiles="C(=O)N", h_bond_type="both",
                  chemical_action_type=ChemicalAction.FORM_AMIDE,
                  random_sampling_weight=1.0,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"donor": True, "acceptor": True}),
    FragmentToken(name="brics_sulfonamide_link", smiles="S(=O)(=O)N", h_bond_type="both",
                  chemical_action_type=ChemicalAction.FORM_AMIDE,
                  random_sampling_weight=0.8,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"donor": True, "acceptor": True}),
    FragmentToken(name="brics_urea_link", smiles="NC(=O)N", h_bond_type="both",
                  chemical_action_type=ChemicalAction.FORM_AMIDE,
                  random_sampling_weight=0.8,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"donor": True, "acceptor": True}),
    FragmentToken(name="brics_carbamate_link", smiles="OC(=O)N", h_bond_type="both",
                  chemical_action_type=ChemicalAction.FORM_AMIDE,
                  random_sampling_weight=0.7,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"donor": True, "acceptor": True}),
    FragmentToken(name="brics_thioether_link", smiles="S", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.EXTEND_LINKER,
                  random_sampling_weight=0.6,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"acceptor": True}),
    FragmentToken(name="brics_acetyl", smiles="C(=O)C", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_HYDROPHOBIC,
                  random_sampling_weight=0.8,
                  interaction_matching_types=["hydrogen_bond", "hydrophobic"],
                  pharmacophore={"acceptor": True, "hydrophobic": True}),
    FragmentToken(name="brics_carboxyl", smiles="C(=O)O", h_bond_type="both",
                  chemical_action_type=ChemicalAction.ADD_DONOR,
                  random_sampling_weight=0.9,
                  interaction_matching_types=["hydrogen_bond", "ionic"],
                  pharmacophore={"donor": True, "acceptor": True, "negative_ionizable": True}),
]


# ─────────────────────────────────────────────────────────────
# 2. HBD/HBA 碎片（氢键供受体）
#    按化学角色拆分的氢键供受体碎片
# ─────────────────────────────────────────────────────────────

HBD_FRAGMENTS = [
    # --- 供体 (HBD) ---
    FragmentToken(name="hbd_hydroxyl", smiles="[OH]", h_bond_type="donor",
                  chemical_action_type=ChemicalAction.ADD_DONOR,
                  random_sampling_weight=1.2,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"donor": True}),
    FragmentToken(name="hbd_primary_amino", smiles="[NH2]", h_bond_type="donor",
                  chemical_action_type=ChemicalAction.ADD_DONOR,
                  random_sampling_weight=1.1,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"donor": True, "positive_ionizable": True}),
    FragmentToken(name="hbd_secondary_amino", smiles="[NH]", h_bond_type="donor",
                  chemical_action_type=ChemicalAction.ADD_DONOR,
                  random_sampling_weight=1.0,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"donor": True, "positive_ionizable": True}),
    FragmentToken(name="hbd_amide_nh", smiles="NC(=O)", h_bond_type="donor",
                  chemical_action_type=ChemicalAction.ADD_DONOR,
                  random_sampling_weight=1.1,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"donor": True}),
    FragmentToken(name="hbd_sulfonamide_nh", smiles="NS(=O)(=O)", h_bond_type="donor",
                  chemical_action_type=ChemicalAction.ADD_DONOR,
                  random_sampling_weight=0.9,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"donor": True}),
    FragmentToken(name="hbd_urea_nh", smiles="NC(=O)N", h_bond_type="donor",
                  chemical_action_type=ChemicalAction.ADD_DONOR,
                  random_sampling_weight=1.0,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"donor": True}),
    FragmentToken(name="hbd_guanidine", smiles="NC(=N)N", h_bond_type="donor",
                  chemical_action_type=ChemicalAction.ADD_DONOR,
                  random_sampling_weight=0.8,
                  interaction_matching_types=["hydrogen_bond", "ionic"],
                  pharmacophore={"donor": True, "positive_ionizable": True}),
    FragmentToken(name="hbd_carboxylic_acid_oh", smiles="OC(=O)", h_bond_type="donor",
                  chemical_action_type=ChemicalAction.ADD_DONOR,
                  random_sampling_weight=0.9,
                  interaction_matching_types=["hydrogen_bond", "ionic"],
                  pharmacophore={"donor": True, "negative_ionizable": True}),
    FragmentToken(name="hbd_thiol", smiles="[SH]", h_bond_type="donor",
                  chemical_action_type=ChemicalAction.ADD_DONOR,
                  random_sampling_weight=0.6,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"donor": True}),
    FragmentToken(name="hbd_tetrazole_nh", smiles="c1nnn[nH]1", h_bond_type="donor",
                  chemical_action_type=ChemicalAction.ADD_DONOR,
                  random_sampling_weight=0.7,
                  interaction_matching_types=["hydrogen_bond", "ionic"],
                  pharmacophore={"donor": True, "negative_ionizable": True}),
    FragmentToken(name="hbd_pyrazole_nh", smiles="c1cc[nH]n1", h_bond_type="donor",
                  chemical_action_type=ChemicalAction.ADD_DONOR,
                  random_sampling_weight=0.7,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"donor": True}),
    FragmentToken(name="hbd_imidazole_nh", smiles="c1cnc[nH]1", h_bond_type="donor",
                  chemical_action_type=ChemicalAction.ADD_DONOR,
                  random_sampling_weight=0.7,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"donor": True}),
]

HBA_FRAGMENTS = [
    # --- 受体 (HBA) ---
    FragmentToken(name="hba_carbonyl", smiles="C(=O)", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_ACCEPTOR,
                  random_sampling_weight=1.2,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"acceptor": True}),
    FragmentToken(name="hba_ether_oxygen", smiles="CO", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_ACCEPTOR,
                  random_sampling_weight=1.0,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"acceptor": True}),
    FragmentToken(name="hba_sulfonyl", smiles="S(=O)(=O)", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_ACCEPTOR,
                  random_sampling_weight=0.8,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"acceptor": True}),
    FragmentToken(name="hba_nitro", smiles="[N+](=O)[O-]", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_ACCEPTOR,
                  random_sampling_weight=0.7,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"acceptor": True}),
    FragmentToken(name="hba_pyridine_n", smiles="c1ccncc1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_ACCEPTOR,
                  random_sampling_weight=0.9,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"acceptor": True, "aromatic": True}),
    FragmentToken(name="hba_pyrimidine_n", smiles="c1ccncn1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_ACCEPTOR,
                  random_sampling_weight=0.8,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"acceptor": True, "aromatic": True}),
    FragmentToken(name="hba_imidazole_n", smiles="c1cnc[nH]1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_ACCEPTOR,
                  random_sampling_weight=0.7,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"acceptor": True}),
    FragmentToken(name="hba_thiazole_n", smiles="c1cscn1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_ACCEPTOR,
                  random_sampling_weight=0.7,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"acceptor": True}),
    FragmentToken(name="hba_morpholine_o", smiles="C1COCCN1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_ACCEPTOR,
                  random_sampling_weight=0.6,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"acceptor": True}),
    FragmentToken(name="hba_phosphoryl", smiles="P(=O)(O)(O)", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_ACCEPTOR,
                  random_sampling_weight=0.5,
                  interaction_matching_types=["hydrogen_bond", "ionic"],
                  pharmacophore={"acceptor": True, "negative_ionizable": True}),
    FragmentToken(name="hba_carboxylate", smiles="C(=O)[O-]", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_ACCEPTOR,
                  random_sampling_weight=0.8,
                  interaction_matching_types=["hydrogen_bond", "ionic"],
                  pharmacophore={"acceptor": True, "negative_ionizable": True}),
]


# ─────────────────────────────────────────────────────────────
# 3. 疏水碎片（Hydrophobic fragments）
#    Alkyl hydrophobe + Aromatic hydrophobe
# ─────────────────────────────────────────────────────────────

HYDROPHOBIC_FRAGMENTS = [
    # --- Alkyl 疏水 ---
    FragmentToken(name="hydro_methyl", smiles="C", h_bond_type="none",
                  chemical_action_type=ChemicalAction.ADD_HYDROPHOBIC,
                  random_sampling_weight=0.8,
                  interaction_matching_types=["hydrophobic"],
                  pharmacophore={"hydrophobic": True}),
    FragmentToken(name="hydro_ethyl", smiles="CC", h_bond_type="none",
                  chemical_action_type=ChemicalAction.ADD_HYDROPHOBIC,
                  random_sampling_weight=0.7,
                  interaction_matching_types=["hydrophobic"],
                  pharmacophore={"hydrophobic": True}),
    FragmentToken(name="hydro_isopropyl", smiles="C(C)C", h_bond_type="none",
                  chemical_action_type=ChemicalAction.ADD_HYDROPHOBIC,
                  random_sampling_weight=0.7,
                  interaction_matching_types=["hydrophobic"],
                  pharmacophore={"hydrophobic": True}),
    FragmentToken(name="hydro_tert_butyl", smiles="C(C)(C)C", h_bond_type="none",
                  chemical_action_type=ChemicalAction.ADD_HYDROPHOBIC,
                  random_sampling_weight=0.6,
                  interaction_matching_types=["hydrophobic"],
                  pharmacophore={"hydrophobic": True}),
    FragmentToken(name="hydro_cyclohexyl", smiles="C1CCCCC1", h_bond_type="none",
                  chemical_action_type=ChemicalAction.ADD_HYDROPHOBIC,
                  random_sampling_weight=0.8,
                  interaction_matching_types=["hydrophobic"],
                  pharmacophore={"hydrophobic": True}),
    FragmentToken(name="hydro_cyclopentyl", smiles="C1CCCC1", h_bond_type="none",
                  chemical_action_type=ChemicalAction.ADD_HYDROPHOBIC,
                  random_sampling_weight=0.7,
                  interaction_matching_types=["hydrophobic"],
                  pharmacophore={"hydrophobic": True}),
    FragmentToken(name="hydro_n_propyl", smiles="CCC", h_bond_type="none",
                  chemical_action_type=ChemicalAction.ADD_HYDROPHOBIC,
                  random_sampling_weight=0.6,
                  interaction_matching_types=["hydrophobic"],
                  pharmacophore={"hydrophobic": True}),
    FragmentToken(name="hydro_n_butyl", smiles="CCCC", h_bond_type="none",
                  chemical_action_type=ChemicalAction.ADD_HYDROPHOBIC,
                  random_sampling_weight=0.5,
                  interaction_matching_types=["hydrophobic"],
                  pharmacophore={"hydrophobic": True}),
    FragmentToken(name="hydro_neopentyl", smiles="CC(C)(C)C", h_bond_type="none",
                  chemical_action_type=ChemicalAction.ADD_HYDROPHOBIC,
                  random_sampling_weight=0.5,
                  interaction_matching_types=["hydrophobic"],
                  pharmacophore={"hydrophobic": True}),
    FragmentToken(name="hydro_adamantyl", smiles="C1C2CC3CC1CC(C2)C3", h_bond_type="none",
                  chemical_action_type=ChemicalAction.ADD_HYDROPHOBIC,
                  random_sampling_weight=0.4,
                  interaction_matching_types=["hydrophobic"],
                  pharmacophore={"hydrophobic": True}),

    # --- Aromatic 疏水 ---
    FragmentToken(name="hydro_phenyl", smiles="c1ccccc1", h_bond_type="none",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=1.0,
                  interaction_matching_types=["hydrophobic", "pi_stacking"],
                  pharmacophore={"hydrophobic": True, "aromatic": True}),
    FragmentToken(name="hydro_naphthyl", smiles="c1ccc2ccccc2c1", h_bond_type="none",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.6,
                  interaction_matching_types=["hydrophobic", "pi_stacking"],
                  pharmacophore={"hydrophobic": True, "aromatic": True}),
    FragmentToken(name="hydro_biphenyl", smiles="c1ccc(-c2ccccc2)cc1", h_bond_type="none",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.5,
                  interaction_matching_types=["hydrophobic", "pi_stacking"],
                  pharmacophore={"hydrophobic": True, "aromatic": True}),
    FragmentToken(name="hydro_indanyl", smiles="C1CC2=CC=CC=C2C1", h_bond_type="none",
                  chemical_action_type=ChemicalAction.ADD_HYDROPHOBIC,
                  random_sampling_weight=0.5,
                  interaction_matching_types=["hydrophobic", "pi_stacking"],
                  pharmacophore={"hydrophobic": True, "aromatic": True}),
]


# ─────────────────────────────────────────────────────────────
# 4. 芳香环模块（Aromatic ring modules）
#    Phenyl + Heteroaromatic
# ─────────────────────────────────────────────────────────────

AROMATIC_RING_FRAGMENTS = [
    # --- 单芳香环 ---
    FragmentToken(name="aryl_phenyl", smiles="c1ccccc1", h_bond_type="none",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=1.0,
                  interaction_matching_types=["hydrophobic", "pi_stacking"],
                  pharmacophore={"aromatic": True}),
    FragmentToken(name="aryl_pyridine_2", smiles="c1ccncc1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.9,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    FragmentToken(name="aryl_pyridine_3", smiles="c1cccnc1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.8,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    FragmentToken(name="aryl_pyrimidine", smiles="c1ccncn1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.8,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    FragmentToken(name="aryl_pyridazine", smiles="c1ccnnc1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.7,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    FragmentToken(name="aryl_pyrazine", smiles="c1cnccn1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.7,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    FragmentToken(name="aryl_triazine", smiles="c1ncncn1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.6,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    FragmentToken(name="aryl_thiophene", smiles="c1ccsc1", h_bond_type="none",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.8,
                  interaction_matching_types=["hydrophobic", "pi_stacking"],
                  pharmacophore={"aromatic": True}),
    FragmentToken(name="aryl_furan", smiles="c1ccoc1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.7,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    FragmentToken(name="aryl_pyrrole", smiles="c1cc[nH]c1", h_bond_type="donor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.7,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "donor": True}),
    FragmentToken(name="aryl_imidazole", smiles="c1cnc[nH]1", h_bond_type="both",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.8,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "donor": True, "acceptor": True}),
    FragmentToken(name="aryl_pyrazole", smiles="c1cc[nH]n1", h_bond_type="both",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.8,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "donor": True, "acceptor": True}),
    FragmentToken(name="aryl_thiazole", smiles="c1cscn1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.7,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    FragmentToken(name="aryl_oxazole", smiles="c1cocn1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.6,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    FragmentToken(name="aryl_isoxazole", smiles="c1conc1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.6,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    FragmentToken(name="aryl_isothiazole", smiles="c1csnc1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.5,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    FragmentToken(name="aryl_1_2_3_triazole", smiles="c1cn[nH]n1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.7,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    FragmentToken(name="aryl_1_2_4_triazole", smiles="c1nc[nH]n1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.7,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    FragmentToken(name="aryl_tetrazole", smiles="c1nnn[nH]1", h_bond_type="both",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.6,
                  interaction_matching_types=["hydrogen_bond", "ionic"],
                  pharmacophore={"aromatic": True, "donor": True, "acceptor": True, "negative_ionizable": True}),
    FragmentToken(name="aryl_oxadiazole_1_3_4", smiles="c1nnoc1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.5,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    FragmentToken(name="aryl_thiadiazole_1_3_4", smiles="c1nnsc1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.5,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    FragmentToken(name="aryl_purine", smiles="c1ncc2nc[nH]c2n1", h_bond_type="both",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.6,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "donor": True, "acceptor": True}),
    FragmentToken(name="aryl_quinazoline", smiles="c1ccc2ncncc2c1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.6,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
]


# ─────────────────────────────────────────────────────────────
# 5. 极性基团（Polar functional groups）
#    Carboxyl, Sulfonamide, Amide, Ester, Urea, Carbamate, etc.
# ─────────────────────────────────────────────────────────────

POLAR_FRAGMENTS = [
    FragmentToken(name="polar_carboxyl", smiles="C(=O)O", h_bond_type="both",
                  chemical_action_type=ChemicalAction.FORM_AMIDE,
                  random_sampling_weight=1.0,
                  interaction_matching_types=["hydrogen_bond", "ionic"],
                  pharmacophore={"donor": True, "acceptor": True, "negative_ionizable": True}),
    FragmentToken(name="polar_carboxylate", smiles="C(=O)[O-]", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_ACCEPTOR,
                  random_sampling_weight=0.8,
                  interaction_matching_types=["hydrogen_bond", "ionic"],
                  pharmacophore={"acceptor": True, "negative_ionizable": True}),
    FragmentToken(name="polar_amide", smiles="C(=O)N", h_bond_type="both",
                  chemical_action_type=ChemicalAction.FORM_AMIDE,
                  random_sampling_weight=1.2,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"donor": True, "acceptor": True}),
    FragmentToken(name="polar_sulfonamide", smiles="S(=O)(=O)N", h_bond_type="both",
                  chemical_action_type=ChemicalAction.FORM_AMIDE,
                  random_sampling_weight=1.0,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"donor": True, "acceptor": True}),
    FragmentToken(name="polar_sulfonamide_2", smiles="NS(=O)(=O)N", h_bond_type="both",
                  chemical_action_type=ChemicalAction.FORM_AMIDE,
                  random_sampling_weight=0.8,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"donor": True, "acceptor": True}),
    FragmentToken(name="polar_ester", smiles="C(=O)OC", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_ACCEPTOR,
                  random_sampling_weight=0.8,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"acceptor": True}),
    FragmentToken(name="polar_urea", smiles="NC(=O)N", h_bond_type="both",
                  chemical_action_type=ChemicalAction.FORM_AMIDE,
                  random_sampling_weight=1.0,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"donor": True, "acceptor": True}),
    FragmentToken(name="polar_carbamate", smiles="OC(=O)N", h_bond_type="both",
                  chemical_action_type=ChemicalAction.FORM_AMIDE,
                  random_sampling_weight=0.8,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"donor": True, "acceptor": True}),
    FragmentToken(name="polar_thiourea", smiles="NC(=S)N", h_bond_type="both",
                  chemical_action_type=ChemicalAction.FORM_AMIDE,
                  random_sampling_weight=0.7,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"donor": True, "acceptor": True}),
    FragmentToken(name="polar_sulfonyl", smiles="S(=O)(=O)", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_ACCEPTOR,
                  random_sampling_weight=0.7,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"acceptor": True}),
    FragmentToken(name="polar_phosphonate", smiles="P(=O)(O)(O)", h_bond_type="both",
                  chemical_action_type=ChemicalAction.ADD_ACCEPTOR,
                  random_sampling_weight=0.5,
                  interaction_matching_types=["hydrogen_bond", "ionic"],
                  pharmacophore={"donor": True, "acceptor": True, "negative_ionizable": True}),
    FragmentToken(name="polar_nitro", smiles="[N+](=O)[O-]", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_ACCEPTOR,
                  random_sampling_weight=0.6,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"acceptor": True}),
    FragmentToken(name="polar_hydroxyl", smiles="[OH]", h_bond_type="both",
                  chemical_action_type=ChemicalAction.ADD_DONOR,
                  random_sampling_weight=1.1,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"donor": True, "acceptor": True}),
    FragmentToken(name="polar_methoxy", smiles="OC", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_ACCEPTOR,
                  random_sampling_weight=0.6,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"acceptor": True}),
    FragmentToken(name="polar_cyano", smiles="C#N", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_ACCEPTOR,
                  random_sampling_weight=0.7,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"acceptor": True}),
    FragmentToken(name="polar_guanidine", smiles="NC(=N)N", h_bond_type="donor",
                  chemical_action_type=ChemicalAction.ADD_DONOR,
                  random_sampling_weight=0.7,
                  interaction_matching_types=["hydrogen_bond", "ionic"],
                  pharmacophore={"donor": True, "positive_ionizable": True}),
]


# ─────────────────────────────────────────────────────────────
# 6. 药效团碎片（Pharmacophore fragments）
#    空间功能模式 — 可跨结构泛化，适合 protein-aware generation
# ─────────────────────────────────────────────────────────────

PHARMACOPHORE_FRAGMENTS = [
    # --- 正电中心 ---
    FragmentToken(name="pharm_ammonium", smiles="[NH3+]", h_bond_type="donor",
                  chemical_action_type=ChemicalAction.ADD_DONOR,
                  random_sampling_weight=0.8,
                  interaction_matching_types=["hydrogen_bond", "ionic"],
                  pharmacophore={"positive_ionizable": True, "donor": True}),
    FragmentToken(name="pharm_guanidinium", smiles="NC(=[NH2+])N", h_bond_type="donor",
                  chemical_action_type=ChemicalAction.ADD_DONOR,
                  random_sampling_weight=0.7,
                  interaction_matching_types=["hydrogen_bond", "ionic"],
                  pharmacophore={"positive_ionizable": True, "donor": True}),
    FragmentToken(name="pharm_imidazolium", smiles="c1cnc[nH+]c1", h_bond_type="donor",
                  chemical_action_type=ChemicalAction.ADD_DONOR,
                  random_sampling_weight=0.6,
                  interaction_matching_types=["hydrogen_bond", "ionic"],
                  pharmacophore={"positive_ionizable": True, "donor": True, "aromatic": True}),
    FragmentToken(name="pharm_piperidinium", smiles="C1CC[NH+]CC1", h_bond_type="donor",
                  chemical_action_type=ChemicalAction.ADD_DONOR,
                  random_sampling_weight=0.6,
                  interaction_matching_types=["ionic"],
                  pharmacophore={"positive_ionizable": True}),

    # --- 负电中心 ---
    FragmentToken(name="pharm_carboxylate", smiles="C(=O)[O-]", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_ACCEPTOR,
                  random_sampling_weight=0.9,
                  interaction_matching_types=["hydrogen_bond", "ionic"],
                  pharmacophore={"negative_ionizable": True, "acceptor": True}),
    FragmentToken(name="pharm_tetrazolate", smiles="c1nnn[n-]1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_ACCEPTOR,
                  random_sampling_weight=0.6,
                  interaction_matching_types=["hydrogen_bond", "ionic"],
                  pharmacophore={"negative_ionizable": True, "acceptor": True}),
    FragmentToken(name="pharm_sulfonate", smiles="S(=O)(=O)[O-]", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_ACCEPTOR,
                  random_sampling_weight=0.5,
                  interaction_matching_types=["hydrogen_bond", "ionic"],
                  pharmacophore={"negative_ionizable": True, "acceptor": True}),
    FragmentToken(name="pharm_phosphonate", smiles="P(=O)([O-])([O-])", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_ACCEPTOR,
                  random_sampling_weight=0.4,
                  interaction_matching_types=["ionic"],
                  pharmacophore={"negative_ionizable": True}),

    # --- HBD 药效团 ---
    FragmentToken(name="pharm_hbd_amide", smiles="NC(=O)", h_bond_type="donor",
                  chemical_action_type=ChemicalAction.ADD_DONOR,
                  random_sampling_weight=1.0,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"donor": True}),
    FragmentToken(name="pharm_hbd_sulfonamide", smiles="NS(=O)(=O)", h_bond_type="donor",
                  chemical_action_type=ChemicalAction.ADD_DONOR,
                  random_sampling_weight=0.8,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"donor": True}),
    FragmentToken(name="pharm_hbd_urea", smiles="NC(=O)N", h_bond_type="donor",
                  chemical_action_type=ChemicalAction.ADD_DONOR,
                  random_sampling_weight=0.9,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"donor": True}),

    # --- HBA 药效团 ---
    FragmentToken(name="pharm_hba_carbonyl", smiles="C(=O)", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_ACCEPTOR,
                  random_sampling_weight=1.0,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"acceptor": True}),
    FragmentToken(name="pharm_hba_pyridine", smiles="c1ccncc1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_ACCEPTOR,
                  random_sampling_weight=0.9,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"acceptor": True, "aromatic": True}),

    # --- 疏水中心 ---
    FragmentToken(name="pharm_hydrophobic_alkyl", smiles="C(C)C", h_bond_type="none",
                  chemical_action_type=ChemicalAction.ADD_HYDROPHOBIC,
                  random_sampling_weight=0.8,
                  interaction_matching_types=["hydrophobic"],
                  pharmacophore={"hydrophobic": True}),
    FragmentToken(name="pharm_hydrophobic_aryl", smiles="c1ccccc1", h_bond_type="none",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.9,
                  interaction_matching_types=["hydrophobic", "pi_stacking"],
                  pharmacophore={"hydrophobic": True, "aromatic": True}),

    # --- 芳香环中心 ---
    FragmentToken(name="pharm_aromatic_phenyl", smiles="c1ccccc1", h_bond_type="none",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=1.0,
                  interaction_matching_types=["pi_stacking", "hydrophobic"],
                  pharmacophore={"aromatic": True}),
    FragmentToken(name="pharm_aromatic_pyridine", smiles="c1ccncc1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.9,
                  interaction_matching_types=["pi_stacking", "hydrogen_bond"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    FragmentToken(name="pharm_aromatic_indole", smiles="c1ccc2[nH]ccc2c1", h_bond_type="donor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.7,
                  interaction_matching_types=["pi_stacking", "hydrogen_bond"],
                  pharmacophore={"aromatic": True, "donor": True}),
]


# ─────────────────────────────────────────────────────────────
# 7. 环系统 / 核心积木（Ring Systems / Core Building Blocks）
#    非常关键 — 很多生成模型把它当主模块
# ─────────────────────────────────────────────────────────────

# 7a. 单环（Monocyclic）
MONOCYCLIC_FRAGMENTS = [
    FragmentToken(name="ring_benzene", smiles="c1ccccc1", h_bond_type="none",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=1.0,
                  interaction_matching_types=["hydrophobic", "pi_stacking"],
                  pharmacophore={"aromatic": True}),
    FragmentToken(name="ring_pyridine", smiles="c1ccncc1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.9,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    FragmentToken(name="ring_pyrimidine", smiles="c1ccncn1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.8,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    FragmentToken(name="ring_pyridazine", smiles="c1ccnnc1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.7,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    FragmentToken(name="ring_pyrazine", smiles="c1cnccn1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.7,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    FragmentToken(name="ring_triazine", smiles="c1ncncn1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.6,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    FragmentToken(name="ring_thiophene", smiles="c1ccsc1", h_bond_type="none",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.8,
                  interaction_matching_types=["hydrophobic", "pi_stacking"],
                  pharmacophore={"aromatic": True}),
    FragmentToken(name="ring_furan", smiles="c1ccoc1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.7,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    FragmentToken(name="ring_pyrrole", smiles="c1cc[nH]c1", h_bond_type="donor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.7,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "donor": True}),
    FragmentToken(name="ring_imidazole", smiles="c1cnc[nH]1", h_bond_type="both",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.8,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "donor": True, "acceptor": True}),
    FragmentToken(name="ring_pyrazole", smiles="c1cc[nH]n1", h_bond_type="both",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.8,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "donor": True, "acceptor": True}),
    FragmentToken(name="ring_thiazole", smiles="c1cscn1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.7,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    FragmentToken(name="ring_oxazole", smiles="c1cocn1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.6,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    FragmentToken(name="ring_isoxazole", smiles="c1conc1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.6,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    FragmentToken(name="ring_1_2_3_triazole", smiles="c1cn[nH]n1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.7,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    FragmentToken(name="ring_1_2_4_triazole", smiles="c1nc[nH]n1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.7,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    FragmentToken(name="ring_tetrazole", smiles="c1nnn[nH]1", h_bond_type="both",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.6,
                  interaction_matching_types=["hydrogen_bond", "ionic"],
                  pharmacophore={"aromatic": True, "donor": True, "acceptor": True, "negative_ionizable": True}),
    FragmentToken(name="ring_oxadiazole_1_3_4", smiles="c1nnoc1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.5,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    FragmentToken(name="ring_thiadiazole_1_3_4", smiles="c1nnsc1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.5,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    # 非芳香单环
    FragmentToken(name="ring_cyclohexane", smiles="C1CCCCC1", h_bond_type="none",
                  chemical_action_type=ChemicalAction.CLOSE_RING,
                  random_sampling_weight=0.7,
                  interaction_matching_types=["hydrophobic"],
                  pharmacophore={"hydrophobic": True}),
    FragmentToken(name="ring_cyclopentane", smiles="C1CCCC1", h_bond_type="none",
                  chemical_action_type=ChemicalAction.CLOSE_RING,
                  random_sampling_weight=0.6,
                  interaction_matching_types=["hydrophobic"],
                  pharmacophore={"hydrophobic": True}),
    FragmentToken(name="ring_piperidine", smiles="C1CCNCC1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.CLOSE_RING,
                  random_sampling_weight=0.8,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"acceptor": True, "positive_ionizable": True}),
    FragmentToken(name="ring_piperazine", smiles="C1CNCCN1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.CLOSE_RING,
                  random_sampling_weight=0.8,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"acceptor": True, "positive_ionizable": True}),
    FragmentToken(name="ring_morpholine", smiles="C1COCCN1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.CLOSE_RING,
                  random_sampling_weight=0.7,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"acceptor": True}),
    FragmentToken(name="ring_pyrrolidine", smiles="C1CCNC1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.CLOSE_RING,
                  random_sampling_weight=0.7,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"acceptor": True, "positive_ionizable": True}),
    FragmentToken(name="ring_azetidine", smiles="C1CNC1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.CLOSE_RING,
                  random_sampling_weight=0.5,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"acceptor": True}),
    FragmentToken(name="ring_oxetane", smiles="C1COC1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.CLOSE_RING,
                  random_sampling_weight=0.5,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"acceptor": True}),
    FragmentToken(name="ring_thiomorpholine", smiles="C1CSCCN1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.CLOSE_RING,
                  random_sampling_weight=0.5,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"acceptor": True}),
    FragmentToken(name="ring_azepane", smiles="C1CCCNCC1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.CLOSE_RING,
                  random_sampling_weight=0.4,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"acceptor": True}),
]

# 7b. 稠环（Fused rings）
FUSED_RING_FRAGMENTS = [
    FragmentToken(name="fused_naphthalene", smiles="c1ccc2ccccc2c1", h_bond_type="none",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.7,
                  interaction_matching_types=["hydrophobic", "pi_stacking"],
                  pharmacophore={"aromatic": True, "hydrophobic": True}),
    FragmentToken(name="fused_indole", smiles="c1ccc2[nH]ccc2c1", h_bond_type="donor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.8,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "donor": True}),
    FragmentToken(name="fused_quinoline", smiles="c1ccc2ncccc2c1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.7,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    FragmentToken(name="fused_isoquinoline", smiles="c1ccc2cnccc2c1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.6,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    FragmentToken(name="fused_quinazoline", smiles="c1ccc2ncncc2c1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.6,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    FragmentToken(name="fused_quinoxaline", smiles="c1ccc2nccnc2c1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.6,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    FragmentToken(name="fused_phthalazine", smiles="c1ccc2nnccc2c1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.5,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    FragmentToken(name="fused_benzimidazole", smiles="c1ccc2[nH]cnc2c1", h_bond_type="both",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.7,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "donor": True, "acceptor": True}),
    FragmentToken(name="fused_benzoxazole", smiles="c1ccc2ocnc2c1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.6,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    FragmentToken(name="fused_benzothiazole", smiles="c1ccc2scnc2c1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.6,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    FragmentToken(name="fused_benzisoxazole", smiles="c1ccc2conc2c1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.5,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    FragmentToken(name="fused_purine", smiles="c1ncc2nc[nH]c2n1", h_bond_type="both",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.6,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "donor": True, "acceptor": True}),
    FragmentToken(name="fused_cinnoline", smiles="c1ccc2nnccc2c1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.5,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    FragmentToken(name="fused_naphthyridine", smiles="c1cncc2nccnc12", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.4,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    FragmentToken(name="fused_indazole", smiles="c1ccc2[nH]ncc2c1", h_bond_type="both",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.6,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "donor": True, "acceptor": True}),
    FragmentToken(name="fused_indoline", smiles="c1ccc2c(c1)CCN2", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.5,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"acceptor": True}),
    FragmentToken(name="fused_isoindoline", smiles="c1ccc2c(c1)CNC2", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.5,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"acceptor": True}),
    FragmentToken(name="fused_tetrahydroquinoline", smiles="c1ccc2c(c1)CCNCC2", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.5,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"acceptor": True}),
    FragmentToken(name="fused_tetrahydroisoquinoline", smiles="c1ccc2c(c1)CCCNC2", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.5,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"acceptor": True}),
    FragmentToken(name="fused_acridine", smiles="c1ccc2nc3ccccc3cc2c1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.3,
                  interaction_matching_types=["pi_stacking", "hydrogen_bond"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    FragmentToken(name="fused_carbazole", smiles="c1ccc2c(c1)[nH]c1ccccc12", h_bond_type="donor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.4,
                  interaction_matching_types=["pi_stacking", "hydrogen_bond"],
                  pharmacophore={"aromatic": True, "donor": True}),
    FragmentToken(name="fused_dibenzofuran", smiles="c1ccc2c(c1)oc1ccccc12", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_AROMATIC,
                  random_sampling_weight=0.3,
                  interaction_matching_types=["pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
]

# 7c. 螺环 / 桥环（Spiro / Bridged）
SPIRO_BRIDGED_FRAGMENTS = [
    FragmentToken(name="spiro_cyclopropane", smiles="C1CC1", h_bond_type="none",
                  chemical_action_type=ChemicalAction.CLOSE_RING,
                  random_sampling_weight=0.5,
                  interaction_matching_types=["hydrophobic"],
                  pharmacophore={"hydrophobic": True}),
    FragmentToken(name="spiro_cyclobutane", smiles="C1CCC1", h_bond_type="none",
                  chemical_action_type=ChemicalAction.CLOSE_RING,
                  random_sampling_weight=0.5,
                  interaction_matching_types=["hydrophobic"],
                  pharmacophore={"hydrophobic": True}),
    FragmentToken(name="spiro_oxetane", smiles="C1COC1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.CLOSE_RING,
                  random_sampling_weight=0.6,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"acceptor": True}),
    FragmentToken(name="spiro_azetidine", smiles="C1CNC1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.CLOSE_RING,
                  random_sampling_weight=0.5,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"acceptor": True}),
    FragmentToken(name="bridge_bicyclo_1_1_1_pentane", smiles="C12CC1CC2", h_bond_type="none",
                  chemical_action_type=ChemicalAction.CLOSE_RING,
                  random_sampling_weight=0.4,
                  interaction_matching_types=["hydrophobic"],
                  pharmacophore={"hydrophobic": True}),
    FragmentToken(name="bridge_norbornane", smiles="C1CC2CC1CC2", h_bond_type="none",
                  chemical_action_type=ChemicalAction.CLOSE_RING,
                  random_sampling_weight=0.3,
                  interaction_matching_types=["hydrophobic"],
                  pharmacophore={"hydrophobic": True}),
    FragmentToken(name="spiro_piperidine_4_oxetane", smiles="C1COC2(C1)CCNC2", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.CLOSE_RING,
                  random_sampling_weight=0.4,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"acceptor": True}),
    FragmentToken(name="spiro_pyrrolidine_3_oxetane", smiles="C1COC2(C1)CNC2", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.CLOSE_RING,
                  random_sampling_weight=0.4,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"acceptor": True}),
]


# ─────────────────────────────────────────────────────────────
# 8. 连接基团（Linker fragments）
#    连接不同碎片片段的柔性/刚性连接子
# ─────────────────────────────────────────────────────────────

LINKER_FRAGMENTS = [
    FragmentToken(name="linker_ethylene", smiles="CC", h_bond_type="none",
                  chemical_action_type=ChemicalAction.EXTEND_LINKER,
                  random_sampling_weight=0.8,
                  interaction_matching_types=["hydrophobic"]),
    FragmentToken(name="linker_propylene", smiles="CCC", h_bond_type="none",
                  chemical_action_type=ChemicalAction.EXTEND_LINKER,
                  random_sampling_weight=0.7,
                  interaction_matching_types=["hydrophobic"]),
    FragmentToken(name="linker_amide", smiles="C(=O)N", h_bond_type="both",
                  chemical_action_type=ChemicalAction.EXTEND_LINKER,
                  random_sampling_weight=1.0,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"donor": True, "acceptor": True}),
    FragmentToken(name="linker_sulfonamide", smiles="S(=O)(=O)N", h_bond_type="both",
                  chemical_action_type=ChemicalAction.EXTEND_LINKER,
                  random_sampling_weight=0.8,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"donor": True, "acceptor": True}),
    FragmentToken(name="linker_ether", smiles="CO", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.EXTEND_LINKER,
                  random_sampling_weight=0.7,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"acceptor": True}),
    FragmentToken(name="linker_ester", smiles="C(=O)OC", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.EXTEND_LINKER,
                  random_sampling_weight=0.6,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"acceptor": True}),
    FragmentToken(name="linker_urea", smiles="NC(=O)N", h_bond_type="both",
                  chemical_action_type=ChemicalAction.EXTEND_LINKER,
                  random_sampling_weight=0.8,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"donor": True, "acceptor": True}),
    FragmentToken(name="linker_carbamate", smiles="OC(=O)N", h_bond_type="both",
                  chemical_action_type=ChemicalAction.EXTEND_LINKER,
                  random_sampling_weight=0.7,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"donor": True, "acceptor": True}),
    FragmentToken(name="linker_triazole", smiles="c1cn[nH]n1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.EXTEND_LINKER,
                  random_sampling_weight=0.6,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"aromatic": True, "acceptor": True}),
    FragmentToken(name="linker_piperazine", smiles="C1CNCCN1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.EXTEND_LINKER,
                  random_sampling_weight=0.7,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"acceptor": True, "positive_ionizable": True}),
    FragmentToken(name="linker_piperidine", smiles="C1CCNCC1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.EXTEND_LINKER,
                  random_sampling_weight=0.6,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"acceptor": True}),
    FragmentToken(name="linker_methylenedioxy", smiles="OCO", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.EXTEND_LINKER,
                  random_sampling_weight=0.5,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"acceptor": True}),
]


# ─────────────────────────────────────────────────────────────
# 9. 化学操作相关碎片（Chemical action mapped）
#    每种化学操作对应的专属碎片子集
# ─────────────────────────────────────────────────────────────

ACTION_MAPPED_FRAGMENTS = [
    # --- add_donor 操作专属 ---
    FragmentToken(name="action_donor_oh", smiles="[OH]", h_bond_type="donor",
                  chemical_action_type=ChemicalAction.ADD_DONOR,
                  random_sampling_weight=1.2,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"donor": True}),
    FragmentToken(name="action_donor_nh2", smiles="[NH2]", h_bond_type="donor",
                  chemical_action_type=ChemicalAction.ADD_DONOR,
                  random_sampling_weight=1.1,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"donor": True, "positive_ionizable": True}),
    FragmentToken(name="action_donor_nhc", smiles="[NH]", h_bond_type="donor",
                  chemical_action_type=ChemicalAction.ADD_DONOR,
                  random_sampling_weight=0.9,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"donor": True}),
    FragmentToken(name="action_donor_amide_nh", smiles="NC(=O)", h_bond_type="donor",
                  chemical_action_type=ChemicalAction.ADD_DONOR,
                  random_sampling_weight=1.0,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"donor": True}),
    FragmentToken(name="action_donor_urea_nh", smiles="NC(=O)N", h_bond_type="donor",
                  chemical_action_type=ChemicalAction.ADD_DONOR,
                  random_sampling_weight=0.9,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"donor": True}),
    FragmentToken(name="action_donor_sulfonamide_nh", smiles="NS(=O)(=O)", h_bond_type="donor",
                  chemical_action_type=ChemicalAction.ADD_DONOR,
                  random_sampling_weight=0.8,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"donor": True}),

    # --- add_acceptor 操作专属 ---
    FragmentToken(name="action_acceptor_c_o", smiles="C(=O)", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_ACCEPTOR,
                  random_sampling_weight=1.1,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"acceptor": True}),
    FragmentToken(name="action_acceptor_pyridine_n", smiles="c1ccncc1", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_ACCEPTOR,
                  random_sampling_weight=0.9,
                  interaction_matching_types=["hydrogen_bond", "pi_stacking"],
                  pharmacophore={"acceptor": True, "aromatic": True}),
    FragmentToken(name="action_acceptor_ether_o", smiles="CO", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_ACCEPTOR,
                  random_sampling_weight=0.8,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"acceptor": True}),
    FragmentToken(name="action_acceptor_sulfonyl", smiles="S(=O)(=O)", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_ACCEPTOR,
                  random_sampling_weight=0.7,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"acceptor": True}),
    FragmentToken(name="action_acceptor_nitro", smiles="[N+](=O)[O-]", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_ACCEPTOR,
                  random_sampling_weight=0.6,
                  interaction_matching_types=["hydrogen_bond"],
                  pharmacophore={"acceptor": True}),
    FragmentToken(name="action_acceptor_carboxylate", smiles="C(=O)[O-]", h_bond_type="acceptor",
                  chemical_action_type=ChemicalAction.ADD_ACCEPTOR,
                  random_sampling_weight=0.7,
                  interaction_matching_types=["hydrogen_bond", "ionic"],
                  pharmacophore={"acceptor": True, "negative_ionizable": True}),
]


# ─────────────────────────────────────────────────────────────
# 汇总：构建完整碎片数据库
# ─────────────────────────────────────────────────────────────

ALL_FRAGMENT_CATEGORIES = {
    "brics": BRICS_FRAGMENTS,
    "hbd": HBD_FRAGMENTS,
    "hba": HBA_FRAGMENTS,
    "hydrophobic": HYDROPHOBIC_FRAGMENTS,
    "aromatic_ring": AROMATIC_RING_FRAGMENTS,
    "polar": POLAR_FRAGMENTS,
    "pharmacophore": PHARMACOPHORE_FRAGMENTS,
    "monocyclic": MONOCYCLIC_FRAGMENTS,
    "fused_ring": FUSED_RING_FRAGMENTS,
    "spiro_bridged": SPIRO_BRIDGED_FRAGMENTS,
    "linker": LINKER_FRAGMENTS,
    "action_mapped": ACTION_MAPPED_FRAGMENTS,
}


def build_allai_fragment_catalog(*, limit: int = 48) -> list[dict[str, object]]:
    """Build a deterministic, prompt-sized catalog for the AllAI renderer.

    The full vocabulary remains available to the planner.  This adapter only
    exposes a stable compact view so a provider can reference an existing
    fragment by ID instead of inventing a new SMILES string.
    """

    if limit < 1:
        return []
    catalog: list[dict[str, object]] = []
    seen: set[tuple[str, str]] = set()
    entries: list[dict[str, object]] = []
    for category, fragments in ALL_FRAGMENT_CATEGORIES.items():
        for fragment in fragments:
            key = (str(fragment.name), str(fragment.smiles))
            if key in seen:
                continue
            seen.add(key)
            pharmacophore = fragment.pharmacophore or {}
            roles = [name for name, enabled in pharmacophore.items() if enabled]
            entries.append({
                "fragment_id": fragment.name,
                "smiles": fragment.smiles,
                "category": category,
                "fragment_type": category,
                "class": fragment.chemical_action_type.value
                if fragment.chemical_action_type is not None else category,
                "role": "+".join(roles) or fragment.h_bond_type,
                "attachment_atoms": list(fragment.attachment_points) or [0],
                "allowed_phases": ["MAIN_CHAIN", "SIDECHAIN"],
                "applicable_positions": ["main_chain", "sidechain"],
                "shared_edge": (
                    category == "fused_ring"
                    or fragment.chemical_action_type is ChemicalAction.FUSE_RING
                ),
            })
    # Keep the compact contract useful for the small linker atoms that are
    # commonly proposed by the existing deterministic smoke transport, while
    # retaining the original category order for the remaining vocabulary.
    priority_smiles = ("C", "N", "O", "F", "C#N", "CC", "CCC")
    priority = [
        item for smiles in priority_smiles
        for item in entries
        if item["smiles"] == smiles
    ]
    priority_keys = {
        (str(item["fragment_id"]), str(item["smiles"])) for item in priority
    }
    ordered = priority + [
        item for item in entries
        if (str(item["fragment_id"]), str(item["smiles"])) not in priority_keys
    ]
    return ordered[:limit]


def build_comprehensive_vocab(vocab, generate_conformers: bool = True) -> int:
    """
    将所有碎片分类添加到词汇库中。跳过已存在的同名或同 SMILES 碎片以去重。
    可选地为每个碎片生成 3D 构象和键信息。

    Args:
        vocab: FragmentVocabulary 实例
        generate_conformers: 是否为每个碎片生成 3D 构象（需要 RDKit）

    Returns:
        成功添加的碎片数
    """
    import logging
    logger = logging.getLogger(__name__)

    total = 0
    seen_names: set[str] = set()
    seen_canonical_smiles: set[str] = set()
    skipped = 0
    conformer_ok = 0
    conformer_fail = 0

    def _canonicalize(smiles: str) -> str:
        """返回 canonical SMILES，失败则返回原始字符串。"""
        try:
            from rdkit import Chem
            mol = Chem.MolFromSmiles(smiles)
            if mol is not None:
                return Chem.MolToSmiles(mol)
        except Exception:
            pass
        return smiles

    for category_name, fragments in ALL_FRAGMENT_CATEGORIES.items():
        for frag in fragments:
            frag.pharmacophore = frag.pharmacophore or {}
            # Deduplication by name
            if frag.name in seen_names:
                skipped += 1
                continue
            seen_names.add(frag.name)

            # Deduplication by canonical SMILES
            if frag.smiles:
                canonical = _canonicalize(frag.smiles)
                if canonical in seen_canonical_smiles:
                    skipped += 1
                    continue
                seen_canonical_smiles.add(canonical)

            # Generate 3D conformer and bond info if requested
            if generate_conformers and frag.smiles:
                try:
                    success = frag.generate_3d_conformer()
                    if success:
                        conformer_ok += 1
                    else:
                        conformer_fail += 1
                except Exception as e:
                    conformer_fail += 1
                    logger.debug(f"Conformer generation failed for {frag.name}: {e}")

            vocab.add_token(frag)
            total += 1

    logger.info(
        f"Fragment vocabulary built: {total} unique fragments "
        f"({skipped} duplicates skipped). "
        f"Conformers: {conformer_ok} OK, {conformer_fail} failed."
    )
    return total


# 碎片统计
def get_fragment_stats() -> dict:
    """获取各分类碎片数量统计。"""
    stats = {}
    total = 0
    for name, frags in ALL_FRAGMENT_CATEGORIES.items():
        stats[name] = len(frags)
        total += len(frags)
    stats["total"] = total
    return stats
