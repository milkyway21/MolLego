"""
MoLego Preliminary Training — 5000 molecules, Stage 1 + Stage 2 + Generation test.
"""
import sys, os, time, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
import numpy as np
from torch.utils.data import DataLoader, Dataset
from rdkit import Chem, RDLogger
from rdkit.Chem import BRICS
RDLogger.DisableLog('rdApp.*')

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

print('=' * 60)
print('MoLego Preliminary Training - 5000 molecules')
print('=' * 60)
t0 = time.time()

# ── 1. Generate molecules ──
print('\n[1/6] Generating 5000 molecules...')

scaffolds = [
    'c1ccccc1', 'c1ccncc1', 'c1ccsc1', 'c1ccoc1', 'c1cc[nH]c1',
    'c1cnc[nH]1', 'c1cc[nH]n1', 'c1cscn1', 'c1nnn[nH]1',
    'C1CCCCC1', 'C1CCNCC1', 'C1COCCN1', 'C1CNCCN1', 'C1CCNC1',
    'c1ccc2ccccc2c1', 'c1ccc2[nH]ccc2c1', 'c1ccc2ncccc2c1',
    'C1COC1', 'C1CNC1', 'C1CC1', 'C1CCC1',
]
substituents = [
    'C', 'CC', 'CCC', 'C(C)C', 'O', 'N', 'S', 'F', 'Cl',
    'C(=O)O', 'C(=O)N', 'C(=O)OC', 'S(=O)(=O)N', 'NC(=O)N',
    'C#N', '[N+](=O)[O-]', 'C(=O)', 'OC', 'NC',
    'c1ccccc1', 'c1ccncc1', 'C1CCNCC1',
]
linkers = ['', 'C', 'CC', 'C(=O)', 'C(=O)N', 'O', 'N']

mol_smiles = set()
attempts = 0
while len(mol_smiles) < 5000 and attempts < 30000:
    attempts += 1
    n_subs = random.randint(1, 3)
    parts = [random.choice(scaffolds)]
    for _ in range(n_subs):
        linker = random.choice(linkers)
        sub = random.choice(substituents)
        parts.append(linker + sub if linker else '.' + sub)
    smi = ''.join(parts)
    mol = Chem.MolFromSmiles(smi)
    if mol and 5 <= mol.GetNumHeavyAtoms() <= 60:
        canon = Chem.MolToSmiles(mol)
        if canon and canon not in mol_smiles:
            mol_smiles.add(canon)

mol_list = list(mol_smiles)[:500]
print(f'  Generated {len(mol_list)} unique molecules')

# ── 2. Build vocabulary and fragment sequences ──
print('\n[2/6] Building vocabulary and fragment sequences...')

from molego.planner.fragment_vocab import FragmentVocabulary
from molego.planner.fragment_database import build_comprehensive_vocab
from molego.data.dataset import PseudoTrajectoryBuilder
from molego.data.interaction_annotations import INTERACTION_TYPES, NUM_INTERACTION_TYPES

vocab = FragmentVocabulary()
build_comprehensive_vocab(vocab, generate_conformers=False)
print(f'  Vocab size: {vocab.size}')

builder = PseudoTrajectoryBuilder(max_trajectories=2)

s2_samples = []
s1_samples = []
failed = 0

for i, smi in enumerate(mol_list):
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        failed += 1
        continue
    try:
        trajectories = builder.build(smi, num_trajectories=2)
    except:
        failed += 1
        continue
    if not trajectories:
        failed += 1
        continue

    n_pocket = random.randint(20, 80)
    atom_types = torch.randint(0, 10, (n_pocket,))
    coords = torch.randn(n_pocket, 3) * 5.0
    features = torch.randn(n_pocket, 6)
    features[:, 2] = (features[:, 2] > 0.5).float()
    features[:, 3] = (features[:, 3] > 0.5).float()
    features[:, 1] = torch.rand(n_pocket)

    interaction_labels = torch.zeros(n_pocket, NUM_INTERACTION_TYPES)
    interaction_labels[:, INTERACTION_TYPES.index('hbond_donor')] = (features[:, 2] > 0.5).float()
    interaction_labels[:, INTERACTION_TYPES.index('hbond_acceptor')] = (features[:, 3] > 0.5).float()
    interaction_labels[:, INTERACTION_TYPES.index('hydrophobic')] = (features[:, 1] > 0.5).float()
    hotspot_labels = (interaction_labels.sum(dim=-1) > 0).float()

    s1_samples.append({
        'atom_types': atom_types, 'coords': coords, 'features': features,
        'hotspot_labels': hotspot_labels,
        'interaction_type_labels': interaction_labels,
        'intensity_labels': hotspot_labels * torch.rand(n_pocket),
    })
    s2_samples.append({
        'atom_types': atom_types, 'coords': coords, 'features': features,
        'trajectories': trajectories,
    })

print(f'  Stage 1 samples: {len(s1_samples)}, Stage 2 samples: {len(s2_samples)}, Failed: {failed}')

# ── 3. Build datasets ──
print('\n[3/6] Building datasets...')

from molego.data.stage2_dataset import Stage2DatasetV2, collate_stage2

class Stage1Dataset(Dataset):
    def __init__(self, samples): self.samples = samples
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx): return self.samples[idx]

def collate_s1(batch):
    max_n = max(s['atom_types'].shape[0] for s in batch)
    B = len(batch)
    atom_types = torch.zeros(B, max_n, dtype=torch.long)
    coords = torch.zeros(B, max_n, 3)
    features = torch.zeros(B, max_n, 6)
    mask = torch.zeros(B, max_n, dtype=torch.bool)
    hotspot_labels = torch.zeros(B, max_n)
    interaction_labels = torch.zeros(B, max_n, NUM_INTERACTION_TYPES)
    intensity_labels = torch.zeros(B, max_n)
    for i, s in enumerate(batch):
        n = s['atom_types'].shape[0]
        atom_types[i, :n] = s['atom_types']
        coords[i, :n] = s['coords']
        features[i, :n] = s['features']
        mask[i, :n] = True
        hotspot_labels[i, :n] = s['hotspot_labels']
        interaction_labels[i, :n] = s['interaction_type_labels']
        intensity_labels[i, :n] = s['intensity_labels']
    return {
        'atom_types': atom_types, 'coords': coords, 'features': features,
        'mask': mask, 'hotspot_labels': hotspot_labels,
        'interaction_type_labels': interaction_labels,
        'intensity_labels': intensity_labels,
    }

s1_ds = Stage1Dataset(s1_samples)
s2_ds = Stage2DatasetV2(s2_samples, vocab, max_seq_len=32, max_pocket_atoms=128)
print(f'  Stage 1: {len(s1_ds)}, Stage 2: {len(s2_ds)}')

# ── 4. Build models ──
print('\n[4/6] Building models...')

from molego.world_model.world_model import InteractionWorldModel
from molego.planner.molecular_planner import MolecularPlanner
from molego.constructor.diffusion_refiner import DiffusionGeometricRefiner
from molego.constructor.constraint_engine import GeometryEnergyConstraintEngine
from molego.scoring.scoring_system import MolecularScoringSystem
from molego.affinity.surrogate_predictor import SurrogateAffinityPredictor
from molego.training.trainer import MoLegoTrainer

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'  Device: {device}')

wm = InteractionWorldModel(hidden_dim=128, num_layers=2, num_heads=4, max_atoms=128)
planner = MolecularPlanner(hidden_dim=128, vocab_size=vocab.size, num_layers=2, num_heads=4, max_atoms=30)
refiner = DiffusionGeometricRefiner(hidden_dim=64, num_layers=2, num_heads=4)
constraint = GeometryEnergyConstraintEngine()
scoring = MolecularScoringSystem()
affinity = SurrogateAffinityPredictor(hidden_dim=128, num_gnn_layers=2)

total_params = sum(p.numel() for p in wm.parameters()) + sum(p.numel() for p in planner.parameters())
print(f'  WM: {sum(p.numel() for p in wm.parameters()):,}, Planner: {sum(p.numel() for p in planner.parameters()):,}')

from molego.utils.paths import resolve_checkpoint_dir
output_dir = str(resolve_checkpoint_dir(None) / 'preliminary')
os.makedirs(output_dir, exist_ok=True)

trainer = MoLegoTrainer(
    world_model=wm, planner=planner, refiner=refiner,
    constraint_engine=constraint, scoring_system=scoring,
    affinity_predictor=affinity, output_dir=output_dir,
    device=device, use_wandb=False, use_amp=(device == 'cuda'),
)
print('  Trainer built OK')

# ── 5. Train Stage 1 ──
print('\n[5/6] Training Stage 1 (3 epochs)...')
s1_dl = DataLoader(s1_ds, batch_size=32, shuffle=True, collate_fn=collate_s1, num_workers=0)
s1_result = trainer.train_stage1(s1_dl, epochs=3, lr=1e-3)
print(f'  Stage 1 losses: {[round(l, 4) for l in s1_result["losses"]]}')

# ── 6. Train Stage 2 ──
print('\n[6/6] Training Stage 2 (3 epochs)...')
s2_dl = DataLoader(s2_ds, batch_size=16, shuffle=True, collate_fn=collate_stage2, num_workers=0)
s2_result = trainer.train_stage2(s2_dl, epochs=3, lr=5e-4)
print(f'  Stage 2 losses: {[round(l, 4) for l in s2_result["losses"]]}')

# ── 7. Test generation ──
print('\n[7/7] Testing molecule generation...')

wm.eval()
planner.eval()

n_pocket = 40
test_atom_types = torch.randint(0, 10, (1, n_pocket)).to(device)
test_coords = torch.randn(1, n_pocket, 3).to(device) * 5.0
test_features = torch.randn(1, n_pocket, 6).to(device)
test_mask = torch.ones(1, n_pocket, dtype=torch.bool).to(device)

with torch.no_grad():
    wm_out = wm(test_atom_types, test_coords, test_features, test_mask)
    memory = wm_out['node_features']

hotspot_type = torch.tensor([1], device=device)
hotspot_intensity = torch.tensor([0.8], device=device)
conf_energy = torch.tensor([0.5], device=device)
interaction_score = torch.tensor([0.6], device=device)

starter_id = vocab.get_starter_fragment_for_hotspot(1)
current_seq = [starter_id]
generated_tokens = [starter_id]

for step in range(10):
    seq_tensor = torch.tensor([current_seq], dtype=torch.long, device=device)
    prev_action = torch.tensor([2], device=device)

    with torch.no_grad():
        out = planner(
            memory, seq_tensor,
            hotspot_type, hotspot_intensity,
            conf_energy, interaction_score,
            prev_action,
        )

    frag_logits = out['fragment_logits'][0, -1, :]
    probs = torch.softmax(frag_logits, dim=-1)
    next_token = torch.multinomial(probs, 1).item()
    current_seq.append(next_token)
    generated_tokens.append(next_token)

print('  Generated fragment sequence:')
for i, tid in enumerate(generated_tokens):
    name = '?'
    for n, t in vocab.tokens.items():
        if t.token_id == tid:
            name = n
            break
    print(f'    step {i}: token_id={tid} ({name})')

elapsed = time.time() - t0
print(f'\n{"=" * 60}')
print(f'Done in {elapsed:.1f}s')
print(f'Stage 1 final loss: {s1_result["losses"][-1]:.4f}')
print(f'Stage 2 final loss: {s2_result["losses"][-1]:.4f}')
print(f'Generated {len(generated_tokens)} fragment tokens')
print(f'Checkpoints: {output_dir}/')
print('=' * 60)
