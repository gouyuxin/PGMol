import argparse
import os
import shutil
import sys
import matplotlib.pyplot as plt
import socket

# 多卡 NCCL 稳定性（等同于 shell: export ...）
os.environ['NCCL_ASYNC_ERROR_HANDLING'] = '1'
os.environ['NCCL_P2P_DISABLE'] = '1'

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.utils.tensorboard
import torch.distributed as distrib

# Ada (sm_89) + torch1.11/cuda11.3：禁用 CUDA JIT fusion，避免 GAT softmax NVRTC 报错
try:
    torch._C._jit_override_can_fuse_on_cpu(False)
    torch._C._jit_override_can_fuse_on_gpu(False)
except Exception:
    pass
from sklearn.metrics import roc_auc_score
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader as TorchDataLoader
from torch_geometric.transforms import Compose
from tqdm.auto import tqdm
from scipy import stats
import seaborn as sns
import pandas as pd

import utils.misc as misc
import utils.train as utils_train
import utils.transforms as trans
from datasets import get_dataset
from datasets.pl_data import FOLLOW_BATCH
from datasets.plip_pairs import AttachPLIPPairs
from datasets.interaction_lmdb import WithInteractionLMDB, collate_keep_interaction_arrs
from utils.esm_pocket import AttachESMPocket, peek_esm_dim
# from models.molopt_score_model import ScorePosNet3D
# 默认 guide_bond；可用 --model_variant 切换到 phore4_3 / phore4_4 / bond_lj
from models.common import add_batch_global_protein_residue_id
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler


MODEL_VARIANTS = {
    'guide_bond': 'models.molopt_score_model_guide_bond',
    'guide_bond_plip': 'models.molopt_score_model_guide_bond_plip',
    'guide_bond_ep': 'models.molopt_score_model_guide_bond_ep',
    'guide_bond_guide': 'models.molopt_score_model_guide_bond_guide',
    'guide_bond_vp': 'models.molopt_score_model_guide_bond_vp',
    'guide_bond_vp_absorb': 'models.molopt_score_model_guide_bond_vp_absorb',
    'guide_bond_side': 'models.molopt_score_model_guide_bond_side',
    'bond_lj': 'models.molopt_score_model_guide_bond_lj',
    'bond_lj_side': 'models.molopt_score_model_guide_bond_lj_side',
    'guide_bond1': 'models.molopt_score_model_guide_bond1',
    'guide_bond2': 'models.molopt_score_model_guide_bond2',
    'guide_bond3': 'models.molopt_score_model_guide_bond3',
    'guide_bond3_old': 'models.molopt_score_model_guide_bond3_old',
    'guide_bond3plus': 'models.molopt_score_model_guide_bond3plus',
    'guide_bond4': 'models.molopt_score_model_guide_bond4',
    'guide_bond4_l2d': 'models.molopt_score_model_guide_bond4_l2d',
    'bond4_l2d': 'models.molopt_score_model_guide_bond4_l2d',
    'guide_bond4_kan': 'models.molopt_score_model_guide_bond4_kan',
    'bond4_kan': 'models.molopt_score_model_guide_bond4_kan',
    'guide_bond4_vp': 'models.molopt_score_model_guide_bond4_vp',
    'bond4_vp': 'models.molopt_score_model_guide_bond4_vp',
    'guide_bond5': 'models.molopt_score_model_guide_bond5',
    'guide_bond6': 'models.molopt_score_model_guide_bond6',
    'guide_bond7': 'models.molopt_score_model_guide_bond7',
    'guide_bond8': 'models.molopt_score_model_guide_bond8',
    'bond8': 'models.molopt_score_model_guide_bond8',
    'guide_bond9': 'models.molopt_score_model_guide_bond9',
    'bond9': 'models.molopt_score_model_guide_bond9',
    'bond5_dbg1': 'models.molopt_score_model_guide_bond5_dbg1',
    'bond5_dbg2': 'models.molopt_score_model_guide_bond5_dbg2',
    'bond5_dbg3': 'models.molopt_score_model_guide_bond5_dbg3',
    'guide_bond5_dbg1': 'models.molopt_score_model_guide_bond5_dbg1',
    'guide_bond5_dbg2': 'models.molopt_score_model_guide_bond5_dbg2',
    'guide_bond5_dbg3': 'models.molopt_score_model_guide_bond5_dbg3',
    'bond4_dbg1': 'models.molopt_score_model_guide_bond4_dbg1',
    'bond4_dbg2': 'models.molopt_score_model_guide_bond4_dbg2',
    'bond4_dbg3': 'models.molopt_score_model_guide_bond4_dbg3',
    'guide_bond4_dbg1': 'models.molopt_score_model_guide_bond4_dbg1',
    'guide_bond4_dbg2': 'models.molopt_score_model_guide_bond4_dbg2',
    'guide_bond4_dbg3': 'models.molopt_score_model_guide_bond4_dbg3',
    'bond_scdr1': 'models.molopt_score_model_guide_bond_scdr1',
    'bond_scdr2': 'models.molopt_score_model_guide_bond_scdr2',
    'bond_scdr3': 'models.molopt_score_model_guide_bond_scdr3',
    'guide_bond_scdr1': 'models.molopt_score_model_guide_bond_scdr1',
    'guide_bond_scdr2': 'models.molopt_score_model_guide_bond_scdr2',
    'guide_bond_scdr3': 'models.molopt_score_model_guide_bond_scdr3',
}


def plip_loss_kwargs(batch):
    kw = dict(
        plip_ligand_index=getattr(batch, 'plip_ligand_index', None),
        plip_protein_index=getattr(batch, 'plip_protein_index', None),
        plip_valid=getattr(batch, 'plip_valid', None),
        plip_pair_index=getattr(batch, 'plip_pair_index', None),
    )
    # ProLIF interaction_arrs（需 WithInteractionLMDB + collate_keep_interaction_arrs）
    if hasattr(batch, 'interaction_arrs'):
        kw['interaction_arrs'] = batch.interaction_arrs
        kw['interaction_valid'] = getattr(batch, 'interaction_valid', None)
    return kw


def build_model_class(variant: str):
    import importlib
    if variant not in MODEL_VARIANTS:
        raise ValueError(f'Unknown --model_variant={variant}, choose from {list(MODEL_VARIANTS)}')
    mod_name = MODEL_VARIANTS[variant]
    try:
        mod = importlib.import_module(mod_name)
    except ModuleNotFoundError as e:
        raise ValueError(
            f'Failed to import model for variant={variant!r} ({mod_name}): {e}'
        ) from e
    if not hasattr(mod, 'ScorePosNet3D_guided_flow'):
        raise ValueError(f'{mod_name} has no ScorePosNet3D_guided_flow')
    return mod.ScorePosNet3D_guided_flow


def call_get_VP_ba_loss(model_module, **kwargs):
    """只传入 get_VP_ba_loss 签名支持的参数（guide_bond 不含残基字段）。"""
    import inspect
    sig = inspect.signature(model_module.get_VP_ba_loss)
    accepted = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return model_module.get_VP_ba_loss(**accepted)


def get_auroc(y_true, y_pred, feat_mode):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    avg_auroc = 0.
    possible_classes = set(y_true)
    for c in possible_classes:
        auroc = roc_auc_score(y_true == c, y_pred[:, c])
        avg_auroc += auroc * np.sum(y_true == c)
        mapping = {
            'basic': trans.MAP_INDEX_TO_ATOM_TYPE_ONLY,
            'add_aromatic': trans.MAP_INDEX_TO_ATOM_TYPE_AROMATIC,
            'full': trans.MAP_INDEX_TO_ATOM_TYPE_FULL
        }
        print(f'atom: {mapping[feat_mode][c]} \t auc roc: {auroc:.4f}')
    return avg_auroc / len(y_true)

def is_port_available(port, host="localhost"):
    """
    Check if a given port is available.
    """
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind((host, port))
        s.close()
        return True
    except OSError:
        s.close()
        return False

def get_pearsonr(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    return stats.pearsonr(y_true, y_pred)


def main(rank, num_gpus):
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='./configs/training_guide.yml')
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--logdir', type=str, default='./logs_paflow')
    parser.add_argument('--tag', type=str, default='')
    parser.add_argument('--loss', type=float, help='count=0.4, nocount=0.2', default=0.2)
    parser.add_argument('--train_report_iter', type=int, default=200)
    parser.add_argument(
        '--model_variant', type=str, default='guide_bond',
        choices=list(MODEL_VARIANTS.keys()),
        help='guide_bond | guide_bond1 | ... | guide_bond7 | bond_lj | bond_lj_1 | phore4_* | pair_bias|kv',
    )
    parser.add_argument(
        '--resume', type=str, default=None,
        help='断点续训：checkpoint .pt 路径（含 model/optimizer/scheduler/iteration）',
    )
    parser.add_argument(
        '--resume_dir', type=str, default=None,
        help='续训时复用的 log 目录；默认取 --resume 所在实验目录（.../checkpoints/xx.pt 的上两级）',
    )
    args = parser.parse_args()

    # Load configs
    config = misc.load_config(args.config)
    config_name = os.path.basename(args.config)[:os.path.basename(args.config).rfind('.')]
    misc.seed_all(config.train.seed)

    # log 目录命名：training_guide_<time>_<model_variant>
    # 避免 configs/training_guide_phore4_20.yml 这类文件名把 variant 写进 prefix 导致重复
    if config_name.startswith('training_guide'):
        log_prefix = 'training_guide'
    else:
        log_prefix = config_name
    log_tag = args.tag if args.tag else args.model_variant

    # Logging
    if rank == 0:
        if args.resume is not None:
            resume_path = os.path.abspath(args.resume)
            if not os.path.isfile(resume_path):
                raise FileNotFoundError(f'--resume not found: {resume_path}')
            if args.resume_dir is not None:
                log_dir = os.path.abspath(args.resume_dir)
            else:
                # .../exp/checkpoints/123.pt -> .../exp
                log_dir = os.path.dirname(os.path.dirname(resume_path))
            ckpt_dir = os.path.join(log_dir, 'checkpoints')
            os.makedirs(ckpt_dir, exist_ok=True)
            vis_dir = os.path.join(log_dir, 'vis')
            os.makedirs(vis_dir, exist_ok=True)
            logger = misc.get_logger('train', log_dir)
            writer = torch.utils.tensorboard.SummaryWriter(log_dir)
            logger.info(f'Resume training from {resume_path}')
            logger.info(f'Reuse log_dir={log_dir}')
            logger.info(args)
            logger.info(config)
        else:
            log_dir = misc.get_new_log_dir(args.logdir, prefix=log_prefix, tag=log_tag)
            ckpt_dir = os.path.join(log_dir, 'checkpoints')
            os.makedirs(ckpt_dir, exist_ok=True)
            vis_dir = os.path.join(log_dir, 'vis')
            os.makedirs(vis_dir, exist_ok=True)
            logger = misc.get_logger('train', log_dir)
            writer = torch.utils.tensorboard.SummaryWriter(log_dir)
            logger.info(args)
            logger.info(config)
            shutil.copyfile(args.config, os.path.join(log_dir, os.path.basename(args.config)))
            shutil.copytree('./configs', os.path.join(log_dir, 'configs'), dirs_exist_ok=True)
            shutil.copytree('./models', os.path.join(log_dir, 'models'), dirs_exist_ok=True)
            shutil.copytree('./scripts', os.path.join(log_dir, 'scripts'), dirs_exist_ok=True)
            shutil.copytree('./utils', os.path.join(log_dir, 'utils'), dirs_exist_ok=True)

    torch.cuda.set_device(rank)
    distrib.init_process_group(
        backend="nccl", rank=rank, world_size=num_gpus, init_method="env://"
    )

    # Transforms
    esm_cache = getattr(config.data, 'esm_cache', None) or ''
    esm_dim = peek_esm_dim(esm_cache)
    protein_featurizer = trans.FeaturizeProteinAtom(esm_dim=esm_dim)
    ligand_featurizer = trans.FeaturizeLigandAtom(config.data.transform.ligand_atom_mode)
    bond_featurizer = trans.FeaturizeLigandBond()
    transform_list = [
        protein_featurizer,
        ligand_featurizer,
        bond_featurizer,
        trans.NormalizeVina(config.data.name)
    ]
    if config.data.transform.random_rot:
        transform_list.append(trans.RandomRotation())
    if esm_dim:
        transform_list.append(AttachESMPocket(esm_cache, pocket_root=config.data.path))
        if rank == 0:
            logger.info(f'ESM pocket cache: {esm_cache} dim={esm_dim}')
    plip_path = getattr(config.data, 'plip_path', None)
    if plip_path:
        transform_list.append(AttachPLIPPairs(plip_path))
        if rank == 0:
            n_plip = len(transform_list[-1].table)
            exists = os.path.isfile(plip_path)
            logger.info(f'PLIP labels: path={plip_path} exists={exists} n={n_plip}')
    transform = Compose(transform_list)

    # Datasets and loaders
    logger.info('Loading dataset...') if rank == 0 else None
    dataset, subsets = get_dataset(
        config=config.data,
        transform=transform
    )
    train_set, val_set = subsets['train'], subsets['test']

    interaction_lmdb = getattr(config.data, 'interaction_lmdb', None) or ''
    use_interaction_lmdb = bool(interaction_lmdb) and os.path.exists(interaction_lmdb)
    if use_interaction_lmdb:
        train_set = WithInteractionLMDB(train_set, interaction_lmdb)
        val_set = WithInteractionLMDB(val_set, interaction_lmdb)
        if rank == 0:
            logger.info(f'ProLIF interaction LMDB: {interaction_lmdb}')
    elif interaction_lmdb and rank == 0:
        logger.warning(f'interaction_lmdb 配置了但不存在，跳过: {interaction_lmdb}')

    logger.info(f'Training: {len(train_set)} Validation: {len(val_set)}') if rank == 0 else None

    # PyG DataLoader 会丢掉自定义 collate_fn；用 torch DataLoader + Batch.from_data_list
    collate_exclude_keys = ['ligand_nbh_list', 'volume', 'area']
    if use_interaction_lmdb:
        collate_exclude_keys = list(collate_exclude_keys) + [
            'interaction_arr', 'ligand_contact_mask', 'interaction_valid',
        ]

    def _collate_fn(batch):
        if use_interaction_lmdb:
            return collate_keep_interaction_arrs(
                batch, follow_batch=FOLLOW_BATCH, exclude_keys=collate_exclude_keys,
            )
        from torch_geometric.data import Batch
        return Batch.from_data_list(
            batch, follow_batch=FOLLOW_BATCH, exclude_keys=collate_exclude_keys,
        )

    train_sampler = DistributedSampler(
            train_set, num_replicas=num_gpus, rank=rank, shuffle=False, drop_last=False
        )

    train_iterator = utils_train.inf_iterator(
        TorchDataLoader(
            train_set,
            batch_size=config.train.batch_size,
            sampler=train_sampler,
            num_workers=config.train.num_workers,
            collate_fn=_collate_fn,
            pin_memory=True,
        )
    )

    if rank == 0:
        val_loader = TorchDataLoader(
            val_set,
            batch_size=config.train.batch_size,
            shuffle=False,
            collate_fn=_collate_fn,
            pin_memory=True,
        )

    # Model
    logger.info('Building model...') if rank == 0 else None
    ScorePosNet3D_guided_flow = build_model_class(args.model_variant)
    if rank == 0:
        logger.info(f'model_variant={args.model_variant} -> {MODEL_VARIANTS[args.model_variant]}')
    # print(protein_featurizer.feature_dim)
    # print(ligand_featurizer.feature_dim)
    # print(bond_featurizer.feature_dim)
    model = ScorePosNet3D_guided_flow(
        config.model,
        protein_atom_feature_dim=protein_featurizer.feature_dim,
        ligand_atom_feature_dim=ligand_featurizer.feature_dim,
        ligand_edge_feature_dim=bond_featurizer.feature_dim
    ).cuda(rank)
    model = DDP(model, device_ids=[rank], output_device=rank)
   
    print(f'protein feature dim: {protein_featurizer.feature_dim} ligand feature dim: {ligand_featurizer.feature_dim}')
    logger.info(f'# trainable parameters: {misc.count_parameters(model) / 1e6:.4f} M') if rank == 0 else None

    # 相互作用：更小 lr + warmup 后再开（见 train.interaction_*）
    interaction_lr_scale = float(getattr(config.train, 'interaction_lr_scale', 1.0))
    interaction_enable_iter = int(getattr(config.train, 'interaction_enable_iter', 0))
    m_cfg = model.module if hasattr(model, 'module') else model
    interaction_desired = bool(getattr(m_cfg, 'use_interaction_mp', False))

    optimizer = utils_train.get_optimizer(
        config.train.optimizer, model, interaction_lr_scale=interaction_lr_scale)
    scheduler = utils_train.get_scheduler(config.train.scheduler, optimizer)

    if rank == 0:
        bb, inter = utils_train.split_backbone_interaction_params(model)
        logger.info(
            f'interaction_lr_scale={interaction_lr_scale} '
            f'interaction_enable_iter={interaction_enable_iter} '
            f'interaction_desired={interaction_desired} '
            f'n_backbone_tensors={len(bb)} n_interaction_tensors={len(inter)} '
            f'param_groups={len(optimizer.param_groups)}'
        )
        for gi, g in enumerate(optimizer.param_groups):
            logger.info(f'  param_group[{gi}] name={g.get("name", "default")} lr={g["lr"]:.6g}')

    # ---- resume ----
    start_it = 1
    best_loss, best_iter = None, None
    if args.resume is not None:
        resume_path = os.path.abspath(args.resume)
        ckpt = torch.load(resume_path, map_location=f'cuda:{rank}')
        state = ckpt['model']
        # DDP 保存的 key 通常带 module.；兼容裸 state_dict
        try:
            model.load_state_dict(state)
        except RuntimeError:
            if not any(k.startswith('module.') for k in state):
                model.module.load_state_dict(state)
            else:
                bare = {k.replace('module.', '', 1): v for k, v in state.items()}
                model.module.load_state_dict(bare)
        if 'optimizer' in ckpt and ckpt['optimizer'] is not None:
            optimizer.load_state_dict(ckpt['optimizer'])
        if 'scheduler' in ckpt and ckpt['scheduler'] is not None:
            scheduler.load_state_dict(ckpt['scheduler'])
        start_it = int(ckpt.get('iteration', 0)) + 1
        best_loss = ckpt.get('best_loss', None)
        best_iter = ckpt.get('best_iter', None)
        ckpt_variant = ckpt.get('model_variant', None)
        if rank == 0:
            if ckpt_variant is not None and ckpt_variant != args.model_variant:
                logger.warning(
                    f'checkpoint model_variant={ckpt_variant} != args.model_variant={args.model_variant}'
                )
            logger.info(
                f'Loaded checkpoint iter={ckpt.get("iteration")} -> continue from {start_it}; '
                f'best_loss={best_loss} best_iter={best_iter}'
            )
        distrib.barrier()

    # 按当前 iter 同步相互作用开关（含 resume）
    interaction_on = [False]  # 用 list 以便闭包修改

    def sync_interaction_schedule(it, log=False):
        want = bool(interaction_desired and it >= interaction_enable_iter)
        if want == interaction_on[0]:
            return
        utils_train.set_interaction_forward_enabled(model, want)
        utils_train.set_interaction_requires_grad(model, want)
        interaction_on[0] = want
        if rank == 0 and log:
            logger.info(
                f'[Interaction] {"ENABLED" if want else "DISABLED"} at iter={it} '
                f'(enable_iter={interaction_enable_iter}, lr_scale={interaction_lr_scale})'
            )

    sync_interaction_schedule(start_it, log=True)

    def train(it):
        sync_interaction_schedule(it, log=(it == interaction_enable_iter))
        model.train()
        optimizer.zero_grad()
        for _ in range(config.train.n_acc_batch):
            batch = next(train_iterator).cuda(rank)
            add_batch_global_protein_residue_id(batch)

            protein_noise = torch.randn_like(batch.protein_pos) * config.train.pos_noise_std
            gt_protein_pos = batch.protein_pos + protein_noise
            results = call_get_VP_ba_loss(
                model.module,
                protein_pos=gt_protein_pos,
                protein_v=batch.protein_atom_feature.float(),
                batch_protein=batch.protein_element_batch,
                protein_residue_id_global=getattr(batch, 'protein_residue_id_global', None),
                protein_atom_name=getattr(batch, 'protein_atom_name', None),

                ligand_pos=batch.ligand_pos,
                ligand_v=batch.ligand_atom_feature_full,
                affinity=batch.affinity.float(),
                batch_ligand=batch.ligand_element_batch,

                ligand_bond_index=batch.ligand_bond_index,
                # ligand_bond_type=batch.ligand_bond_type,
                f_edge_index=batch.f_edge_index, 
                f_edge_attr=batch.f_edge_attr, 
                f_edge_attr_batch=batch.f_edge_attr_batch,
                **plip_loss_kwargs(batch),
            )
            loss, loss_pos, loss_v, loss_exp = results['loss'], results['loss_pos'], results['loss_v'], results['loss_ba']
            loss = loss / config.train.n_acc_batch
            loss.backward()
        orig_grad_norm = clip_grad_norm_(model.parameters(), config.train.max_grad_norm)
        optimizer.step()

        if rank==0 and it % args.train_report_iter == 0:
            lr_msg = ' | '.join(
                f'{g.get("name", i)}={g["lr"]:.6g}' for i, g in enumerate(optimizer.param_groups)
            )
            contact_msg = ''
            if 'loss_contact' in results and torch.is_tensor(results['loss_contact']):
                contact_msg += ' | c %.4f' % float(results['loss_contact'])
            if 'contact_pos_frac' in results and torch.is_tensor(results['contact_pos_frac']):
                contact_msg += ' | pos %.3f' % float(results['contact_pos_frac'])
            if 'loss_macro' in results and torch.is_tensor(results['loss_macro']):
                contact_msg += ' | m %.4f' % float(results['loss_macro'])
            if 'loss_residue_site' in results and torch.is_tensor(results['loss_residue_site']):
                contact_msg += ' | rs %.4f' % float(results['loss_residue_site'])
            if 'loss_interaction' in results and torch.is_tensor(results['loss_interaction']):
                contact_msg += ' | ix %.6f' % float(results['loss_interaction'])
            logger.info(
                '[Train] Iter %d | Loss %.6f (pos %.6f | v %.6f | ba %.6f%s) | Lr: %s | Grad Norm: %.6f | inter=%s' % (
                    it, loss, loss_pos, loss_v, loss_exp, contact_msg, lr_msg, orig_grad_norm,
                    'on' if interaction_on[0] else 'off',
                )
            )
            for k, v in results.items():
                if torch.is_tensor(v) and v.squeeze().ndim == 0:
                    writer.add_scalar(f'train/{k}', v, it)
            writer.add_scalar('train/lr', optimizer.param_groups[0]['lr'], it)
            if len(optimizer.param_groups) > 1:
                writer.add_scalar('train/lr_interaction', optimizer.param_groups[1]['lr'], it)
            writer.add_scalar('train/grad', orig_grad_norm, it)
            writer.add_scalar('train/interaction_on', 1.0 if interaction_on[0] else 0.0, it)
            writer.flush()
        # torch.cuda.empty_cache()
        # return results['t'], results['loss_pos_all']


    def validate(it):
        sync_interaction_schedule(it, log=False)
        # fix time steps
        sum_loss, sum_loss_pos, sum_loss_v, sum_loss_exp, sum_n = 0, 0, 0, 0, 0
        sum_loss_edge, sum_loss_len, sum_loss_box, sum_loss_count = 0, 0, 0, 0
        sum_loss_contact = 0
        sum_loss_macro = 0
        sum_loss_residue_site = 0
        sum_loss_interaction = 0
        all_pred_v, all_true_v , all_pred_exp, all_true_exp= [], [], [], []
        with torch.no_grad():
            model.eval()
            for batch in tqdm(val_loader, desc='Validate'):
                batch = batch.cuda(rank)
                add_batch_global_protein_residue_id(batch)
                batch_size = batch.num_graphs
                results = call_get_VP_ba_loss(
                    model.module,
                    protein_pos=batch.protein_pos,
                    protein_v=batch.protein_atom_feature.float(),
                    batch_protein=batch.protein_element_batch,
                    ligand_pos=batch.ligand_pos,
                    ligand_v=batch.ligand_atom_feature_full,
                    batch_ligand=batch.ligand_element_batch,
                    affinity = batch.affinity.float(),

                    ligand_bond_index=batch.ligand_bond_index,
                    f_edge_index=batch.f_edge_index, 
                    f_edge_attr=batch.f_edge_attr, 
                    f_edge_attr_batch=batch.f_edge_attr_batch,

                    protein_residue_id_global=getattr(batch, 'protein_residue_id_global', None),
                    protein_atom_name=getattr(batch, 'protein_atom_name', None),
                    **plip_loss_kwargs(batch),
                )
                loss, loss_pos, loss_v, loss_exp, pred_exp = results['loss'], results['loss_pos'], results['loss_v'], results['loss_ba'], results['pred_ba']
                loss_edge, loss_len, loss_box = results['loss_edge'], results['loss_len'], results['loss_box']

                sum_loss += float(loss) * batch_size
                sum_loss_pos += float(loss_pos) * batch_size
                sum_loss_v += float(loss_v) * batch_size
                sum_loss_exp += float(loss_exp) * batch_size
                sum_loss_edge += float(loss_edge) * batch_size
                sum_loss_len += float(loss_len) * batch_size
                sum_loss_box += float(loss_box) * batch_size
                if 'loss_contact' in results and torch.is_tensor(results['loss_contact']):
                    sum_loss_contact += float(results['loss_contact']) * batch_size
                if 'loss_macro' in results and torch.is_tensor(results['loss_macro']):
                    sum_loss_macro += float(results['loss_macro']) * batch_size
                if 'loss_residue_site' in results and torch.is_tensor(results['loss_residue_site']):
                    sum_loss_residue_site += float(results['loss_residue_site']) * batch_size
                if 'loss_interaction' in results and torch.is_tensor(results['loss_interaction']):
                    sum_loss_interaction += float(results['loss_interaction']) * batch_size

                sum_n += batch_size
                all_pred_v.append(results['ligand_v_recon'].detach().cpu().numpy())
                all_true_v.append(batch.ligand_atom_feature_full.detach().cpu().numpy())
                all_pred_exp.append(pred_exp.detach().cpu().numpy())
                all_true_exp.append(batch.affinity.float().detach().cpu().numpy())

        avg_loss = sum_loss / sum_n
        avg_loss_pos = sum_loss_pos / sum_n
        avg_loss_v = sum_loss_v / sum_n
        avg_loss_exp = sum_loss_exp / sum_n
        avg_loss_edge = sum_loss_edge / sum_n
        avg_loss_len = sum_loss_len / sum_n
        avg_loss_box = sum_loss_box / sum_n
        avg_loss_contact = sum_loss_contact / sum_n
        avg_loss_macro = sum_loss_macro / sum_n
        avg_loss_residue_site = sum_loss_residue_site / sum_n
        avg_loss_interaction = sum_loss_interaction / sum_n
        avg_loss_count = 0

        atom_auroc = get_auroc(np.concatenate(all_true_v), np.concatenate(all_pred_v, axis=0),
                               feat_mode=config.data.transform.ligand_atom_mode)

        if config.train.scheduler.type == 'plateau':
            scheduler.step(avg_loss)
        elif config.train.scheduler.type == 'warmup_plateau':
            scheduler.step_ReduceLROnPlateau(avg_loss)
        else:
            scheduler.step()

        logger.info(
            '[Validate] Iter %05d | Loss %.6f | Loss pos %.6f | Loss v %.6f e-3 | Loss exp %.6f e-3 | '
            'Loss edge %.6f e-3 | Loss len %.6f | Loss box %.6f | Loss count %.6f | '
            'Loss contact %.6f | Loss macro %.6f | Loss residue site %.6f | Loss ix %.6f | '
            'Avg atom auroc %.6f' % (
                it, avg_loss, avg_loss_pos, avg_loss_v * 1000, avg_loss_exp * 1000,
                avg_loss_edge * 1000, avg_loss_len, avg_loss_box, avg_loss_count,
                avg_loss_contact, avg_loss_macro, avg_loss_residue_site,
                avg_loss_interaction, atom_auroc
            )
        )
        writer.add_scalar('val/loss', avg_loss, it)
        writer.add_scalar('val/loss_pos', avg_loss_pos, it)
        writer.add_scalar('val/loss_v', avg_loss_v, it)
        writer.add_scalar('val/loss_exp', avg_loss_exp, it)
        writer.add_scalar('val/loss_contact', avg_loss_contact, it)
        writer.add_scalar('val/loss_macro', avg_loss_macro, it)
        writer.add_scalar('val/loss_residue_site', avg_loss_residue_site, it)
        writer.add_scalar('val/loss_interaction', avg_loss_interaction, it)
        # writer.add_scalar('val/pcc', exp_pearsonr[0], it)
        # writer.add_figure('val/pcc_fig', sns.lmplot(data=pd.DataFrame({
        #         'pred': np.concatenate(all_pred_ba, axis=0),
        #         'true': np.concatenate(all_true_ba, axis=0)
        #     }), x='pred', y='true').set(title='pcc %.6f | pvalue %.6f'%(exp_pearsonr[0], exp_pearsonr[1])).fig,it)
        writer.flush()
        # torch.cuda.empty_cache()
        return avg_loss


    def _pack_ckpt(it):
        return {
            'config': config,
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'iteration': it,
            'best_loss': best_loss,
            'best_iter': best_iter,
            'model_variant': args.model_variant,
        }

    try:
        if rank == 0:
            logger.info(f'Start training from iter={start_it} to {config.train.max_iters}')
        for it in range(start_it, config.train.max_iters + 1):
            train(it)

            # 周期性保存 latest，方便断点续训
            save_freq = int(getattr(config.train, 'save_freq', 0) or 0)
            if rank == 0 and save_freq > 0 and it % save_freq == 0:
                latest_path = os.path.join(ckpt_dir, 'latest.pt')
                torch.save(_pack_ckpt(it), latest_path)
                logger.info(f'[Checkpoint] saved {latest_path}')

            if it % config.train.val_freq == 0 or it == config.train.max_iters:
                distrib.barrier()
                torch.cuda.empty_cache()
                if rank == 0:
                    val_loss = validate(it)
                    # 每次验证都更新 latest.pt
                    latest_path = os.path.join(ckpt_dir, 'latest.pt')
                    torch.save(_pack_ckpt(it), latest_path)
                    # 正常：val < best 才存；一旦 best < 0.6，放宽为 val < best+0.03 也存
                    best_save_threshold = 0.6
                    best_save_margin = 0.03
                    if best_loss is None:
                        should_save = True
                    elif best_loss < best_save_threshold:
                        should_save = val_loss < best_loss + best_save_margin
                    else:
                        should_save = val_loss < best_loss

                    if should_save:
                        is_new_best = best_loss is None or val_loss < best_loss
                        if is_new_best:
                            logger.info(f'[Validate] Best val loss achieved: {val_loss:.6f}')
                            best_loss, best_iter = val_loss, it
                        else:
                            logger.info(
                                f'[Validate] Near-best save: val={val_loss:.6f} '
                                f'(best={best_loss:.6f}+{best_save_margin}, threshold={best_save_threshold})'
                            )
                        ckpt_path = os.path.join(ckpt_dir, '%d.pt' % it)
                        torch.save(_pack_ckpt(it), ckpt_path)
                        if is_new_best:
                            # 同步一份 best.pt 方便 --resume
                            torch.save(_pack_ckpt(it), os.path.join(ckpt_dir, 'best.pt'))
                    else:
                        logger.info(f'[Validate] Val loss is not improved. '
                                    f'Best val loss: {best_loss:.6f} at iter {best_iter}')
                torch.cuda.empty_cache()
                distrib.barrier()
    except KeyboardInterrupt:
        if rank == 0:
            interrupt_path = os.path.join(ckpt_dir, 'interrupt.pt')
            torch.save(_pack_ckpt(it), interrupt_path)
            logger.info(f'Terminating... saved {interrupt_path}')
        distrib.barrier()

if __name__ == "__main__":
    torch.multiprocessing.set_start_method('spawn')
    os.environ["MASTER_ADDR"] = "localhost"

    # Start from port 12355 and find an available port
    port = 12355
    while not is_port_available(port) and port < 13000:
        port += 1

    if port >= 13000:
        raise ValueError("Could not find an available port between 12355 and 13000")

    os.environ["MASTER_PORT"] = str(port)
    num_gpus = torch.cuda.device_count()
    print("num_gpus: ", num_gpus)
    torch.multiprocessing.spawn(main, args=(num_gpus,), nprocs=num_gpus, join=True)