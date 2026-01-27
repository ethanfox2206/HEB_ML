import argparse
import os
import sys
import numpy as np
import pandas as pd
from pymatgen.core import Structure
import pickle
from includes import feature_generator as features_generator

def h_tian(k, G):
    k = np.asarray(k)
    G = np.asarray(G)
    return 0.92 * np.power(k, 1.137) * np.power(G, 0.708)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument(
        '--bulk_model',
        type=str,
        required=True,
        help = 'path to bulk model'
    )

    parser.add_argument(
        '--shear_model',
        type=str,
        required=True,
        help = 'path to shear model'
    )

    parser.add_argument(
        '--files',
        nargs='+',
        help='path to input file(s) (POSCAR, CIF, etc) (use nn or cc models) (currently only cc models are supported for new compounds)'
    )

    parser.add_argument(
        '--chem_formula',
        nargs='+',
        help='chemical formula(s) of compouds you wish to predict (use cc models)'
    )

    args = parser.parse_args()

    if args.files:
        valid_files = []
        for f in args.files:
            if not os.path.isfile(f):
                print(f'File not found {args.files}')
                sys.exit(1)
            valid_files.append(f)
        
        feats = []
        for f in valid_files:
            name = ''.join(Structure.from_file(filename=f).symbol_set)
            print(name)
            feats.append(features_generator(name))

    if args.chem_formula:
        for formula in args.chem_formula:
            feats.append(features_generator(formula))

    feats_df = pd.DataFrame(feats).set_index('Material')
    print(feats_df.index)

    with open(args.bulk_model, 'rb') as f:
        bulk_model = pickle.load(f)
    
    with open(args.shear_model, 'rb') as f:
        shear_model = pickle.load(f)

    bulk_pred = bulk_model.predict(feats_df.values)
    shear_pred = shear_model.predict(feats_df.values)

    hardness = h_tian(k = shear_pred/bulk_pred, G = shear_pred)

    results = pd.DataFrame(
        {
            'K':bulk_pred,
            'G':shear_pred,
            'Hv_tian': hardness
        },
        index=feats_df.index
    )

    print(results)
