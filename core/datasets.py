"""Federations used in the experiments: (client name, MedMNIST flag, classes, modality, source)."""

FEDERATIONS = {
    "primary": [
        ("almaty_pathmnist", "pathmnist", 9,
         "colorectal cancer histology", "Kather et al."),
        ("astana_pneumoniamnist", "pneumoniamnist", 2,
         "pediatric chest X-ray", "Kermany et al."),
        ("karaganda_bloodmnist", "bloodmnist", 8,
         "blood cell microscopy", "Acevedo et al."),
    ],
    "external": [
        ("clinic_derma", "dermamnist", 7,
         "dermatoscopy", "HAM10000, Tschandl et al."),
        ("clinic_organ", "organamnist", 11,
         "abdominal CT", "LiTS, Bilic et al. / Xu et al."),
        ("clinic_tissue", "tissuemnist", 8,
         "kidney cortex microscopy", "Broad Bioimage, Ljosa et al."),
    ],
    "small": [
        ("clinic_retina", "retinamnist", 5,
         "fundus photography", "DeepDRiD"),
        ("clinic_breast", "breastmnist", 2,
         "breast ultrasound", "Al-Dhabyani et al."),
        ("clinic_oct", "octmnist", 4,
         "optical coherence tomography", "Kermany et al."),
    ],
}

from .profile import FEATURE_DIM  # noqa: E402,F401  (CLS size of the active backbone, core/profile.py)
