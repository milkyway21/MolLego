"""Deterministic English serialization for protein-only pocket predictions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ..data.interaction_annotations import INTERACTION_TYPES


_DISPLAY_NAMES = {
    "hbond_donor": "hydrogen-bond donor",
    "hbond_acceptor": "hydrogen-bond acceptor",
    "hydrophobic": "hydrophobic contact",
    "pi_stacking": "pi-stacking",
    "ionic": "ionic interaction",
    "cation_pi": "cation-pi",
    "metal_or_halogen": "metal or halogen interaction",
}


def render_pocket_report(
    residue_predictions: Sequence[Mapping[str, object]],
    *,
    top_k: int = 10,
    hotspot_threshold: float = 0.5,
    source: str = "protein-only model prediction",
) -> str:
    """Render an auditable English summary without inventing residue facts."""

    selected = [
        prediction
        for prediction in residue_predictions
        if float(prediction.get("hotspot_probability", 0.0)) >= hotspot_threshold
    ][:top_k]
    lines = [
        "Pocket interaction summary",
        f"Source: {source}.",
        (
            f"The model identified {len(selected)} high-confidence predicted "
            "interaction hotspot residues."
        ),
    ]
    if not selected:
        lines.append("No residue passed the configured hotspot probability threshold.")
    else:
        lines.append("Top predicted hotspot residues:")
        for prediction in selected:
            residue_id = str(prediction.get("residue_id", "unknown residue"))
            probability = float(prediction.get("hotspot_probability", 0.0))
            intensity = float(prediction.get("intensity", 0.0))
            interactions = prediction.get("interaction_intensities", {})
            ranked_types = sorted(
                (
                    (float(value), name)
                    for name, value in dict(interactions).items()
                    if name in INTERACTION_TYPES
                ),
                reverse=True,
            )
            labels = [
                _DISPLAY_NAMES[name]
                for value, name in ranked_types[:3]
                if value >= 0.5
            ]
            interaction_text = ", ".join(labels) if labels else "unspecified interaction"
            lines.append(
                f"- {residue_id}: {interaction_text}; hotspot probability "
                f"{probability:.2f}; intensity {intensity:.2f}."
            )
    lines.extend(
        [
            "Interpretation: interaction types are geometry-supervised model "
            "predictions, not experimentally confirmed mechanisms.",
            "The report does not yet encode a fragment growth direction or remove "
            "the non-growth side of the pocket.",
        ]
    )
    return "\n".join(lines)

