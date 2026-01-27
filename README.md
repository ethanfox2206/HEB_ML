## Description

This repository is here to provide the data and trained machine learning models to predict the mechanical properties of a given material. Derived from the following paper (link)

## Data

The structures used to train the xgb models are located in the `CONTCARS` directory. The mechanical properties of those compounds are documented in the `properties/mech_props.csv` file.

## Usage

To use the models trained only on chemical compostion, use predict.py and specify the path to bulk and shear models in addition to either providing strucutre files or chemical formulas. It will print out a pandas df with bulk, shear, and hardness.

## Citation

TBD

## Enviroment

- python 3.12.9
- pymatgen 2025.6.14
- pandas 2.3.2
- xgboost 3.0.1