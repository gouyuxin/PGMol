"""导出测试集口袋/配体相对路径与绝对路径到 txt。"""
import argparse
import os
import sys

import torch
from easydict import EasyDict

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from datasets import get_dataset


def main():
    parser = argparse.ArgumentParser(description='Save test-set pocket paths to txt')
    parser.add_argument(
        '--path', type=str,
        default='/home/gouyuxin/DMDiff/data/crossdocked/crossdocked_v1.1_rmsd1.0_pocket10_bond',
        help='dataset root (same as training_guide.yml data.path)',
    )
    parser.add_argument(
        '--split', type=str,
        default='/home/gouyuxin/DMDiff/data/crossdocked/crossdocked_pocket10_pose_split_bond.pt',
        help='split pt (same as training_guide.yml data.split)',
    )
    parser.add_argument(
        '--out', type=str,
        default='./data/testset_100_pocket_paths.txt',
        help='output txt path',
    )
    parser.add_argument(
        '--name', type=str, default='pl',
        help='dataset name for get_dataset',
    )
    args = parser.parse_args()

    _, subsets = get_dataset(config=EasyDict({
        'name': args.name,
        'path': args.path,
        'split': args.split,
    }))
    test_set = subsets['test']
    print(f'test set size: {len(test_set)}')

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or '.', exist_ok=True)
    with open(args.out, 'w') as f:
        f.write('# idx\tprotein_rel\tligand_rel\tprotein_abs\tligand_abs\n')
        for i in range(len(test_set)):
            data = test_set[i]
            protein_rel = data.protein_filename
            ligand_rel = data.ligand_filename
            protein_abs = os.path.join(args.path, protein_rel)
            ligand_abs = os.path.join(args.path, ligand_rel)
            f.write(f'{i}\t{protein_rel}\t{ligand_rel}\t{protein_abs}\t{ligand_abs}\n')

    print(f'saved {len(test_set)} entries -> {os.path.abspath(args.out)}')


if __name__ == '__main__':
    main()
