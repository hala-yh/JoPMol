import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import random
import numpy as np
import pandas as pd
import torch

import sascorer
from fcd_torch import FCD
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs, QED, MACCSkeys, Crippen
from rdkit.Chem import rdMolDescriptors
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
import Levenshtein as lev

DATA_DIR = os.environ.get("DATA_DIR", "./data")
input_path = os.path.join(DATA_DIR, "generation_test_logP_SA_only_text_06W.csv")
label_path = os.path.join(DATA_DIR, "generation_test_logP_SA_only_text_06W.csv")
train_path = os.path.join(DATA_DIR, "train_4chemical.csv")

SEED = 2026
DIVERSITY_MAX_N = 800
OTD_MAX_N = 400
OTD_REG = 0.05
OTD_ITERS = 200
OTD_EPS = 1e-9


def mol_from_smiles(s):
    try:
        return Chem.MolFromSmiles(s)
    except Exception:
        return None


def is_valid_smiles(s):
    return mol_from_smiles(s) is not None


def canonical_smiles(s):
    m = mol_from_smiles(s)
    return Chem.MolToSmiles(m, canonical=True) if m else None


def sa_score(mol):
    try:
        return sascorer.calculateScore(mol)
    except Exception:
        return None


def compute_avg_sa(smiles_list):
    mols = [mol_from_smiles(s) for s in smiles_list]
    sas = [sa_score(m) for m in mols if m]
    return float(np.mean(sas)) if sas else 0.0


def logp_score(mol):
    try:
        return Crippen.MolLogP(mol)
    except Exception:
        return None


def compute_avg_logp(smiles_list):
    mols = [mol_from_smiles(s) for s in smiles_list]
    logps = [logp_score(m) for m in mols if m]
    return float(np.mean(logps)) if logps else 0.0


def qed_score(mol):
    try:
        return QED.qed(mol)
    except Exception:
        return None


def morgan_fp(mol, radius=2, nBits=2048):
    return AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=nBits)


def atom_pair_fp(mol, nBits=2048):
    return rdMolDescriptors.GetHashedAtomPairFingerprint(mol, nBits=nBits)


def calc_atom_pair_pairwise(gen_list, label_list, nBits=2048):
    vals = []
    for g, t in zip(gen_list, label_list):
        mg, mt = mol_from_smiles(g), mol_from_smiles(t)
        if not (mg and mt):
            continue
        fpg = atom_pair_fp(mg, nBits=nBits)
        fpt = atom_pair_fp(mt, nBits=nBits)
        vals.append(DataStructs.DiceSimilarity(fpg, fpt))
    return float(np.mean(vals)) if vals else 0.0


def morgan_similarity(mol1, mol2):
    fp1 = morgan_fp(mol1)
    fp2 = morgan_fp(mol2)
    return DataStructs.TanimotoSimilarity(fp1, fp2)


def rdkit_similarity(mol1, mol2):
    return DataStructs.TanimotoSimilarity(
        AllChem.RDKFingerprint(mol1),
        AllChem.RDKFingerprint(mol2),
    )


def maccs_similarity(mol1, mol2):
    fp1 = MACCSkeys.GenMACCSKeys(mol1)
    fp2 = MACCSkeys.GenMACCSKeys(mol2)
    return DataStructs.TanimotoSimilarity(fp1, fp2)


def compute_pairwise_metrics(smiles_a, smiles_b):
    mols_a = [mol_from_smiles(s) for s in smiles_a]
    mols_b = [mol_from_smiles(s) for s in smiles_b]
    common = [(a, b) for a, b in zip(mols_a, mols_b) if a and b]
    if not common:
        return 0, 0, 0, 0

    morgan = [morgan_similarity(a, b) for a, b in common]
    rdkit = [rdkit_similarity(a, b) for a, b in common]
    maccs = [maccs_similarity(a, b) for a, b in common]

    qed_vals = []
    for a, b in common:
        qa, qb = qed_score(a), qed_score(b)
        if qa is not None and qb is not None:
            qed_vals.append((qa + qb) / 2)

    return (
        float(np.mean(morgan)) if morgan else 0.0,
        float(np.mean(rdkit)) if rdkit else 0.0,
        float(np.mean(maccs)) if maccs else 0.0,
        float(np.mean(qed_vals)) if qed_vals else 0.0,
    )


def calc_uniqueness(smiles_list):
    canon = [canonical_smiles(s) for s in smiles_list]
    canon = [s for s in canon if s]
    return len(set(canon)) / len(canon) if canon else 0.0


def calc_novelty(gen_list, train_list):
    gen_set = set([s for s in gen_list if isinstance(s, str)])
    train_set = set([s for s in train_list if isinstance(s, str)])
    novel = [g for g in gen_set if g not in train_set]
    return len(novel) / len(gen_set) if gen_set else 0.0


def calc_levenshtein(gen_list, label_list):
    scores = [
        lev.distance(g, t)
        for g, t in zip(gen_list, label_list)
        if isinstance(g, str) and isinstance(t, str)
    ]
    return float(np.mean(scores)) if scores else 0.0


def calc_bleu(gen_smiles, label_smiles):
    gen_cleaned = [list(s) for s in gen_smiles if isinstance(s, str)]
    label_cleaned = [[list(s)] for s in label_smiles if isinstance(s, str)]
    smooth_fn = SmoothingFunction().method1
    return (
        corpus_bleu(label_cleaned, gen_cleaned, smoothing_function=smooth_fn)
        if label_cleaned and gen_cleaned
        else 0.0
    )


def calc_diversity_morgan(gen_smiles, max_n=DIVERSITY_MAX_N, seed=SEED):
    rng = random.Random(seed)
    canon = [canonical_smiles(s) for s in gen_smiles]
    canon = [s for s in canon if s]
    if len(canon) < 2:
        return 0.0

    if len(canon) > max_n:
        canon = rng.sample(canon, max_n)

    mols = [mol_from_smiles(s) for s in canon]
    fps = [morgan_fp(m) for m in mols if m]
    n = len(fps)
    if n < 2:
        return 0.0

    sims = []
    for i in range(n - 1):
        row = DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1 :])
        sims.extend(row)

    mean_sim = float(np.mean(sims)) if sims else 0.0
    return 1.0 - mean_sim


def lcs_length(a: str, b: str) -> int:
    if not a or not b:
        return 0
    n, m = len(a), len(b)
    prev = [0] * (m + 1)
    cur = [0] * (m + 1)
    for i in range(1, n + 1):
        ai = a[i - 1]
        for j in range(1, m + 1):
            if ai == b[j - 1]:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = max(prev[j], cur[j - 1])
        prev, cur = cur, prev
    return prev[m]


def calc_lcs_smiles_pairwise(gen_list, label_list, normalize=True):
    vals = []
    for g, t in zip(gen_list, label_list):
        if not (isinstance(g, str) and isinstance(t, str)):
            continue
        if len(g) == 0 or len(t) == 0:
            continue
        L = lcs_length(t, g)
        if normalize:
            vals.append(L / max(len(t), len(g)))
        else:
            vals.append(L)
    return float(np.mean(vals)) if vals else 0.0


def calc_dice_pairwise(gen_list, label_list):
    vals = []
    for g, t in zip(gen_list, label_list):
        mg, mt = mol_from_smiles(g), mol_from_smiles(t)
        if not (mg and mt):
            continue
        fpg = morgan_fp(mg)
        fpt = morgan_fp(mt)
        vals.append(DataStructs.DiceSimilarity(fpg, fpt))
    return float(np.mean(vals)) if vals else 0.0


def _sinkhorn_uniform(C, reg=OTD_REG, iters=OTD_ITERS, eps=OTD_EPS):
    K = np.exp(-C / max(reg, eps)).astype(np.float64) + eps
    n, m = C.shape

    a = np.ones(n, dtype=np.float64) / n
    b = np.ones(m, dtype=np.float64) / m

    u = np.ones(n, dtype=np.float64)
    v = np.ones(m, dtype=np.float64)

    for _ in range(iters):
        Ku = K @ v
        u = a / (Ku + eps)
        Kv = K.T @ u
        v = b / (Kv + eps)

    P = (u[:, None] * K) * v[None, :]
    cost = float(np.sum(P * C))
    return cost


def calc_otd_label_gen(label_smiles, gen_smiles, max_n=OTD_MAX_N, seed=SEED):
    rng = random.Random(seed)

    lab = [canonical_smiles(s) for s in label_smiles]
    gen = [canonical_smiles(s) for s in gen_smiles]
    lab = [s for s in lab if s]
    gen = [s for s in gen if s]

    if len(lab) == 0 or len(gen) == 0:
        return 0.0

    if len(lab) > max_n:
        lab = rng.sample(lab, max_n)
    if len(gen) > max_n:
        gen = rng.sample(gen, max_n)

    lab_mols = [mol_from_smiles(s) for s in lab]
    gen_mols = [mol_from_smiles(s) for s in gen]
    lab_fps = [morgan_fp(m) for m in lab_mols if m]
    gen_fps = [morgan_fp(m) for m in gen_mols if m]

    n, m = len(lab_fps), len(gen_fps)
    if n == 0 or m == 0:
        return 0.0

    C = np.zeros((n, m), dtype=np.float64)
    for i in range(n):
        sims = DataStructs.BulkTanimotoSimilarity(lab_fps[i], gen_fps)
        C[i, :] = 1.0 - np.array(sims, dtype=np.float64)

    return _sinkhorn_uniform(C, reg=OTD_REG, iters=OTD_ITERS, eps=OTD_EPS)


def main():
    random.seed(SEED)
    np.random.seed(SEED)

    df = pd.read_csv(input_path, header=None)
    label_df = pd.read_csv(label_path, header=None)
    train_df = pd.read_csv(train_path, header=None)

    generated = df.iloc[:, 2].astype(str).tolist()
    labels = label_df.iloc[:, 1].astype(str).tolist()
    train_smiles = train_df.iloc[:, 1].astype(str).tolist()

    valid_gen = []
    valid_label = []
    for g, t in zip(generated, labels):
        if is_valid_smiles(g):
            valid_gen.append(g)
            valid_label.append(t)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    fcd = FCD(device=device, n_jobs=8)
    try:
        fcd_score = fcd(valid_label, valid_gen)
    except Exception as e:
        fcd_score = f"FCD failed: {e}"

    morgan, rdkit, maccs, qed = compute_pairwise_metrics(valid_label, valid_gen)
    logp = compute_avg_logp(valid_gen)
    sa = compute_avg_sa(valid_gen)
    validity = len(valid_gen) / len(generated) if generated else 0.0
    uniqueness = calc_uniqueness(valid_gen)
    novelty = calc_novelty(valid_gen, train_smiles)
    lev_dist = calc_levenshtein(valid_gen, valid_label)
    bleu_score = calc_bleu(valid_gen, valid_label)

    diversity = calc_diversity_morgan(valid_gen, max_n=DIVERSITY_MAX_N, seed=SEED)
    lcs_norm = calc_lcs_smiles_pairwise(valid_gen, valid_label, normalize=True)
    dice = calc_dice_pairwise(valid_gen, valid_label)
    try:
        otd = calc_otd_label_gen(valid_label, valid_gen, max_n=OTD_MAX_N, seed=SEED)
    except Exception as e:
        otd = f"OTD failed: {e}"
    atom_pair = calc_atom_pair_pairwise(valid_gen, valid_label, nBits=2048)

    print("=== Evaluation Results ===")
    print(f"Validity: {validity:.4f}, Uniqueness: {uniqueness:.4f}, Novelty: {novelty:.4f}")
    print(f"Levenshtein: {lev_dist:.4f}, BLEU: {bleu_score:.4f}")
    print(f"Morgan: {morgan:.4f}, RDKit: {rdkit:.4f}, MACCS: {maccs:.4f}, QED: {qed:.4f}")
    print(f"FCD: {fcd_score}, LogP: {logp:.4f}, SA: {sa:.4f}")
    print("=== Added Metrics ===")
    print(f"Diversity (gen internal, 1-meanTanimoto): {diversity:.4f} (max_n={DIVERSITY_MAX_N})")
    print(f"LCS (pairwise, normalized by max len): {lcs_norm:.4f}")
    print(f"Dice (pairwise, Morgan FP): {dice:.4f}")
    print(f"Atom-Pair (pairwise, Dice over atom-pair FP): {atom_pair:.4f}")


if __name__ == "__main__":
    main()
