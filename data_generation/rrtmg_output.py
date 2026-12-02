from io import TextIOBase

import numpy as np


def _read_rrtmg_output(f: TextIOBase, nlev, nband):
    toa_lw = np.zeros(nband)
    htr_lw = np.zeros(nlev)
    spectral_htr_lw = np.zeros((nband, nlev))

    lines = f.readlines()

    i = 0
    i += 3 # header
    i += 1 # heating rate not defined at top boundary
    for lev in range(nlev):
        _, _, _, _, _, htr = lines[i].split()
        htr_lw[lev] = htr
        i += 1
    i += 1

    for band in range(nband):
        i += 3
        _, _, f_up_toa, _, _, _ = lines[i].split()
        toa_lw[band] = f_up_toa
        for lev in range(nlev):
            spectral_htr_lw[band, lev] = lines[i + lev + 1].split()[-1]
        i += (nlev + 1)
        i += 1

    # RRTMG prints layers from TOA down; our pressure coordinate is surface up.
    return toa_lw, htr_lw[::-1], spectral_htr_lw[:, ::-1]


def read_rrtmg_output(f: TextIOBase, nlev, nband):
    return _read_rrtmg_output(f, nlev, nband)[:2]


def read_rrtmg_spectral_output(f: TextIOBase, nlev, nband):
    return _read_rrtmg_output(f, nlev, nband)


def read_rrtmg_gpoint_output(f: TextIOBase, ngpoint=140):
    rows = [line.split() for line in f.readlines()[1:]]
    return np.array([float(row[4]) for row in rows])
