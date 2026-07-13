import argparse
import os
from pathlib import Path
from rdkit import Chem
import torch as th
from transformers import set_seed
from improved_diffusion import gaussian_diffusion as gd
from improved_diffusion.respace import SpacedDiffusion
from improved_diffusion import dist_util, logger
from improved_diffusion.transformer_model2 import TransformerNetModel2
from improved_diffusion.script_util import (
    model_and_diffusion_defaults,
    add_dict_to_argparser,
)
from mydatasets import ChEBIdataset
from mytokenizers import regexTokenizer

def main():
    set_seed(150)
    args = create_argparser().parse_args()
    Path(args.output_path).expanduser().parent.mkdir(parents=True, exist_ok=True)
    logger.configure()
    args.sigma_small = True
    if args.experiment == 'random1':
        args.experiment = 'random'

    logger.log("Creating model and diffusion...")
    tokenizer = regexTokenizer()

    model = TransformerNetModel2(
        in_channels=32,
        model_channels=128,
        dropout=0.1,
        use_checkpoint=False,
        config_name=args.bert_config_path,
        training_mode='e2e',
        vocab_size=len(tokenizer),
        experiment_mode='lm',
        logits_mode=1,
        hidden_size=1024,
        num_attention_heads=16,
        num_hidden_layers=12,
    )

    diffusion = SpacedDiffusion(
        use_timesteps=[i for i in range(0, 2000, 10)],
        betas=gd.get_named_beta_schedule('sqrt', 2000),
        model_mean_type=gd.ModelMeanType.START_X,
        model_var_type=gd.ModelVarType.FIXED_LARGE,
        loss_type=gd.LossType.E2E_MSE,
        rescale_timesteps=True,
        model_arch='transformer',
        training_mode='e2e',
    )

    model.load_state_dict(dist_util.load_state_dict(args.model_path, map_location="cpu"))

    logger.log(f'Model parameter count: {sum(p.numel() for p in model.parameters())}')
    model.to(dist_util.dev())
    model.eval()

    logger.log("Sampling...")
    print(f"Number of samples: {args.num_samples}")

    dataset = ChEBIdataset(
        dir=args.dataset_dir,
        smi_tokenizer=tokenizer,
        split=args.split,
        replace_desc=False
    )

    desc = [(
        dataset[i]['desc_state'],
        dataset[i]['desc_mask'],
        dataset[i]['smiles'],
        dataset[i]['gene_expression'],
        dataset[i]['chemical_metric'],
    ) for i in range(args.num_samples)]
    answers = [item[2] for item in desc]

    embedding_weight = th.nn.Parameter(model.word_embedding.weight.clone().cpu(), requires_grad=False)
    all_samples = []
    num_done = 0

    while num_done < args.num_samples:
        id_end = min(num_done + args.batch_size, args.num_samples)
        desc_state = th.concat([i[0] for i in desc[num_done:id_end]], dim=0)
        desc_mask = th.concat([i[1] for i in desc[num_done:id_end]], dim=0)
        desc_gene = th.concat([i[3] for i in desc[num_done:id_end]], dim=0)
        desc_props = th.concat([i[4] for i in desc[num_done:id_end]], dim=0)

        model_kwargs = {}
        sample_fn = diffusion.p_sample_loop if not args.use_ddim else diffusion.ddim_sample_loop
        sample_shape = (id_end - num_done, 256, model.in_channels)

        sample = sample_fn(
            model,
            sample_shape,
            clip_denoised=args.clip_denoised,
            denoised_fn=None,
            model_kwargs=model_kwargs,
            top_p=args.top_p,
            progress=True,
            desc=(desc_state, desc_mask, desc_gene, desc_props)
        )

        all_samples.append(sample)
        num_done = id_end

    sample = th.concat(all_samples, dim=0)
    x_t = sample.to(dist_util.dev())
    logits = model.get_logits(x_t)
    sample = th.topk(logits, k=1, dim=-1).indices.squeeze(-1)

    decoded = tokenizer.decode(sample)

    with open(args.output_path, 'w') as f:
        for i, mol in enumerate(decoded):
            f.write(mol.replace('[PAD]', '') + '   ||   ' + answers[i] + '\n')

    # with open(args.output_path) as f:
    #     all_smiles = [line.strip().split('||')[0].strip().replace('[EOS]', '').replace('[SOS]', '') for line in f.readlines()]


def create_argparser():
    defaults = dict(
        clip_denoised=False,
        num_samples=1377,
        batch_size=128,
        use_ddim=False,
        top_p=1.0,
        split='test',
        model_path='checkpoints/PLAIN_ema_0.9999_160000.pt',
        output_path='results/generated_molecules.txt',
        dataset_dir='data/',
        bert_config_path='models/bert-base-uncased'
    )
    defaults.update(model_and_diffusion_defaults())
    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, defaults)
    return parser

if __name__ == "__main__":
    main()
