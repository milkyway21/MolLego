"""
碎片图片批量生成器。
从 fragment_database.py 提取所有碎片 SMILES，生成 2D 结构图保存到本地。
"""

import sys
import os
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from rdkit import Chem
from rdkit.Chem import Draw, AllChem
from rdkit.Chem.Draw import rdMolDraw2D

# Output directory
IMG_DIR = Path(__file__).parent.resolve() / "fragment_images"
IMG_DIR.mkdir(exist_ok=True)

# ──── Extract all fragments from fragment_database ────
def get_all_fragments():
    """Import and extract all fragment tokens from the database."""
    from molego.planner.fragment_database import ALL_FRAGMENT_CATEGORIES

    all_frags = []
    for category_name, frags in ALL_FRAGMENT_CATEGORIES.items():
        if frags is None:
            continue
        for frag in frags:
            all_frags.append((category_name, frag))

    return all_frags


def generate_fragment_image(mol, name, size=(300, 300)):
    """Generate a 2D structure image for a molecule."""
    try:
        # Compute 2D coordinates
        AllChem.Compute2DCoords(mol)

        # Draw
        drawer = rdMolDraw2D.MolDraw2DCairo(size[0], size[1])
        opts = drawer.drawOptions()
        opts.addAtomIndices = False
        opts.addStereoAnnotation = False
        opts.bondLineWidth = 2
        opts.fixedFontSize = 14
        drawer.DrawMolecule(mol)
        drawer.FinishDrawing()

        return drawer.GetDrawingText()
    except Exception as e:
        print(f"  [WARN] Draw failed for {name}: {e}")
        return None


def generate_fragment_image_fallback(mol, name, size=(300, 300)):
    """Fallback using PIL-based drawer."""
    try:
        AllChem.Compute2DCoords(mol)
        img = Draw.MolToImage(mol, size=size)
        return img
    except Exception as e:
        print(f"  [WARN] Fallback draw failed for {name}: {e}")
        return None


def main():
    print(f"Output directory: {IMG_DIR}")
    print(f"Loading fragments from fragment_database.py...")

    fragments = get_all_fragments()
    print(f"Found {len(fragments)} fragments total.\n")

    success = 0
    failed = 0
    failed_names = []

    for source, frag in fragments:
        name = frag.name
        smiles = frag.smiles

        # Try to parse SMILES
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            print(f"  [FAIL] {name}: invalid SMILES '{smiles}'")
            failed += 1
            failed_names.append((name, smiles, "invalid SMILES"))
            continue

        # Try Cairo first, then fallback to PIL
        png_data = generate_fragment_image(mol, name)

        if png_data:
            out_path = IMG_DIR / f"{name}.png"
            with open(out_path, "wb") as f:
                f.write(png_data)
            success += 1
        else:
            # Try PIL fallback
            img = generate_fragment_image_fallback(mol, name)
            if img:
                out_path = IMG_DIR / f"{name}.png"
                img.save(str(out_path))
                success += 1
            else:
                failed += 1
                failed_names.append((name, smiles, "render failed"))

    print(f"\n{'='*50}")
    print(f"Done! Success: {success}, Failed: {failed}")
    print(f"Images saved to: {IMG_DIR}")

    if failed_names:
        print(f"\nFailed fragments:")
        for name, smiles, reason in failed_names:
            print(f"  {name}: {smiles} ({reason})")

    # Generate an index.html for quick preview
    generate_index(success, failed, fragments)


def generate_index(success, failed, fragments):
    """Generate a simple HTML index for previewing fragment images."""
    html = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>MoLego Fragment Gallery</title>
<style>
body{font-family:sans-serif;background:#f5f8fc;margin:20px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:12px}
.card{background:#fff;border:1px solid #d0daea;border-radius:8px;padding:10px;text-align:center}
.card img{max-width:100%;height:auto;border-radius:4px}
.name{font-size:11px;font-weight:600;margin-top:6px;color:#1a2a3a}
.smiles{font-size:9px;color:#7a8ea0;word-break:break-all;font-family:monospace}
.badge{font-size:9px;padding:1px 6px;border-radius:3px;display:inline-block;margin-top:3px}
.badge-ok{background:#e6f7ee;color:#16a34a}
.badge-fail{background:#fee2e2;color:#dc2626}
h1{color:#2563eb}
.stats{margin-bottom:16px;font-size:14px;color:#4a6080}
</style></head><body>
<h1>🧬 MoLego Fragment Gallery</h1>
<div class="stats">
"""
    html += f"Total: {len(fragments)} fragments | "
    html += f'<span style="color:#16a34a">✓ {success}</span> | '
    html += f'<span style="color:#dc2626">✗ {failed}</span>\n'
    html += '</div><div class="grid">\n'

    for source, frag in fragments:
        name = frag.name
        smiles = frag.smiles
        img_path = IMG_DIR / f"{name}.png"
        if img_path.exists():
            html += f'<div class="card"><img src="fragment_images/{name}.png" loading="lazy">'
            html += f'<div class="name">{name}</div>'
            html += f'<div class="smiles">{smiles}</div>'
            html += f'<span class="badge badge-ok">✓ {source}</span></div>\n'

    html += '</div></body></html>'

    index_path = Path(__file__).parent.resolve() / "fragment_gallery.html"
    with open(index_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"\nPreview gallery: {index_path}")


if __name__ == "__main__":
    main()
