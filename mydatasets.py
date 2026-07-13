from torch.utils.data import DataLoader, Dataset, DistributedSampler
import torch
import random
from rdkit import Chem
from rdkit import RDLogger
import csv

RDLogger.DisableLog('rdApp.*')

def get_dataloader(dataset, batchsize, rank, world_size):
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True)

    def collate(batch):
        toked_smis = [i['tok_smiles'] for i in batch]
        desc_states = [i['desc_state'] for i in batch]
        desc_mask = [i['desc_mask'] for i in batch]
        corrupted_toked_smis = [i['corrupted_toked_smis'] for i in batch]
        gene_expression = [i['gene_expression'] for i in batch]
        chemical_metric = [i['chemical_metric'] for i in batch]
        return (
            torch.concat(toked_smis, dim=0),
            torch.concat(desc_states, dim=0),
            torch.concat(desc_mask, dim=0),
            torch.concat(corrupted_toked_smis, dim=0),
            torch.concat(gene_expression, dim=0),
            torch.concat(chemical_metric, dim=0)
        )

    dataloader = DataLoader(
        dataset,
        batch_size=batchsize,
        shuffle=False,
        collate_fn=collate,
        sampler=sampler
    )

    def cycle():
        ec = 0
        while True:
            dataloader.sampler.set_epoch(ec)
            for i in dataloader:
                yield i
            ec += 1

    return iter(cycle())

class ChEBIdataset(Dataset):
    def __init__(self, dir, smi_tokenizer, split, replace_desc=False, pre=None, prob=0, load_state=True,
                 corrupt_prob=0.0, mask_desc=False):
        super().__init__()
        self.dir = dir
        self.smi_tokenizer = smi_tokenizer
        self.split = split
        self.replace_desc = replace_desc
        self.pre = pre
        self.prob = prob
        self.corrupt_prob = corrupt_prob
        self.mask_desc = mask_desc
        assert split in ['train', 'test', 'validation', 'mini', 'train_val_256',
                         'AKT1', 'AKT2', 'AURKB', 'CTSK', 'EGFR', 'HDAC1', 'MTOR', 'PIK3CA', 'SMAD3', 'TP53']
        self.ori_data = self.get_ori_data()
        self.load_state = load_state
        if load_state:
            self.desc_state = self.get_desc_state()

    def get_desc_state(self):
        import os.path as osp
        file_path = osp.join(self.dir, self.split + '_desc_states_256.pt')
        return torch.load(file_path)

    def get_ori_data(self):
        import os.path as osp
        res = []
        file_path = osp.join(self.dir, self.split + '.csv')
        if self.split == 'train' and not osp.exists(file_path):
            file_path = osp.join(self.dir, 'train_3chem.csv')
        with open(file_path, 'r') as f:
            reader = csv.reader(f)
            for i, line in enumerate(reader):
                gene_id = line[0].strip()
                smiles = line[2].strip()
                desc = line[3].strip() if len(line) > 3 else ""
                chemical_metric = [float(x) for x in line[4:7]]
                gene_expression = [float(x) for x in line[7:]]
                res.append((gene_id, smiles, desc, gene_expression, chemical_metric))
        return res

    def __len__(self):
        return len(self.ori_data)

    def permute(self, smiles):
        p = random.random()
        if p < self.prob:
            return changeorder(smiles, shuffle=True)
        else:
            return smiles

    def __getitem__(self, idx):
        data = self.ori_data[idx]
        dic = {'cid': data[0], 'smiles': self.permute(data[1]), 'desc': data[2], 'gene_expression': data[3]}
        dic['gene_expression'] = torch.tensor(dic['gene_expression'], dtype=torch.float32).unsqueeze(0)
        dic['chemical_metric'] = torch.tensor(data[4], dtype=torch.float32).unsqueeze(0)
        dic['tok_smiles'] = self.smi_tokenizer(dic['smiles'])
        dic['corrupted_toked_smis'] = self.smi_tokenizer.corrupt(dic['smiles']) \
            if random.random() < self.corrupt_prob else dic['tok_smiles']
        dic['tok_desc'] = None
        dic['desc_mask'] = None
        if self.load_state:
            dic['desc_state'] = self.desc_state[data[0]]['states']
            dic['desc_mask'] = self.desc_state[data[0]]['mask']
            if self.mask_desc:
                dic['desc_state'] = torch.zeros_like(dic['desc_state'])
                dic['desc_mask'] = torch.ones_like(dic['desc_mask'])
        return dic

def changeorder(smiles, shuffle):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        print("Invalid SMILES in dataset")
    Chem.Kekulize(mol)
    atom_indices = [atom.GetIdx() for atom in mol.GetAtoms()]
    if shuffle:
        random.shuffle(atom_indices)
    reordered_mol = Chem.RenumberAtoms(mol, atom_indices)
    new_smiles = Chem.MolToSmiles(reordered_mol, kekuleSmiles=True)
    return new_smiles
