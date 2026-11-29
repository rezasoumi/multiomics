"""Shared disease keys, cluster counts, and label → truth helpers.

``kirc_filt`` is BRCA-matched top-variance KIRC (data/KIRC/data_filtered/).
``kirc`` remains the raw wide tables (stress-test appendix).
"""

NUM_CLUST = {
    'lihc': 2,
    'coad': 4,
    'kirc': 2,
    'kirc_filt': 2,
    'brca': 5,
}

# MOCSS-style optimizer defaults used by Methods 1–3 / M2+OMI sweeps.
LR_BY_DISEASE = {
    'brca': 0.0004,
    'kirc': 0.0002,
    'kirc_filt': 0.0002,
    'coad': 0.0002,
    'lihc': 0.0002,
}
WEIGHT_DECAY_BY_DISEASE = {
    'brca': 0.0007,
    'kirc': 0.0007,
    'kirc_filt': 0.0007,
    'coad': 0.0007,
    'lihc': 0.0007,
}

# Diseases with load_data support for the main AE / OMIDIENT sweeps.
SUPPORTED_SWEEP_DISEASES = ('brca', 'kirc', 'kirc_filt', 'coad', 'lihc')

KIRC_LIKE = ('kirc', 'kirc_filt')


def is_kirc_like(disease):
    return disease in KIRC_LIKE


def truth_from_label(disease, label):
    """Map raw label array from load_data / test split to 1d integer subtypes."""
    import numpy as np

    if disease == 'coad':
        return label.flatten().astype('int')
    if disease == 'lihc':
        lst = label[:, 0].flatten()
        unique_vals = list(set(lst))
        mapping = {val: idx for idx, val in enumerate(unique_vals)}
        return np.asarray([mapping[val] for val in lst])
    if disease in KIRC_LIKE:
        # class2 column (see data/KIRC/label.csv)
        return label[:, 1].flatten().astype('int')
    return label.flatten()
