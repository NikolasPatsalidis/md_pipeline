"""
<workflow_name>: <what this script computes or builds>.

Usage (run.sh passes the settings of config.sh):
    python run.py --gro data/system.gro --itps data/mol.itp --trr data/traj.trr --out output/result.pickle
"""
import argparse
import os

import md_pipeline as mdp


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--gro', required=True)
    p.add_argument('--itps', nargs='+', required=True)
    p.add_argument('--trr', required=True)
    p.add_argument('--out', default='output/result.pickle')
    a = p.parse_args()
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)

    obj = mdp.Analysis(a.gro, a.itps)
    obj.read_file(a.trr)
    result = {'natoms': obj.natoms, 'nframes': obj.nframes}   # <your analysis>

    mdp.ass.save_data(result, a.out)
    print(f'{obj.nframes} frames -> {a.out}')


if __name__ == '__main__':
    main()
