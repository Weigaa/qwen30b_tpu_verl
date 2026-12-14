"""Controlled prediction errors, applied after immutable guard calibration."""
import hashlib

MODES=('normal','under_0p7','over_1p3','mixed')


def factor(prompt_identity, mode):
    if mode not in MODES:
        raise ValueError(f'Unknown forecast perturbation {mode!r}')
    if mode=='normal':return 1.
    if mode=='under_0p7':return .7
    if mode=='over_1p3':return 1.3
    # Identity rather than prompt position keeps Mixed stable under reordering.
    return .7 if hashlib.sha256(prompt_identity.encode()).digest()[0]%2==0 else 1.3


def perturb(stats_by_input, mode, factory):
    if mode=='normal':return stats_by_input
    return {key:factory(tuple(factor(key,mode)*n for n in stat.lengths),
        predicted_tail=factor(key,mode)*stat.load) for key,stat in stats_by_input.items()}
