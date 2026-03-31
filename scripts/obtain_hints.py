import numpy as np
import os
import json

ATOMIC_SYMBOLS = (
    'H', 'He', 'Li', 'Be', 'B', 'C', 'N', 'O', 'F', 'Ne',
    'Na', 'Mg', 'Al', 'Si', 'P', 'S', 'Cl', 'Ar', 'K', 'Ca',
    'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn',
    'Ga', 'Ge', 'As', 'Se', 'Br', 'Kr', 'Rb', 'Sr', 'Y', 'Zr',
    'Nb', 'Mo', 'Tc', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd', 'In', 'Sn',
    'Sb', 'Te', 'I', 'Xe', 'Cs', 'Ba', 'La', 'Ce', 'Pr', 'Nd',
    'Pm', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb',
    'Lu', 'Hf', 'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt', 'Au', 'Hg',
    'Tl', 'Pb', 'Bi', 'Po', 'At', 'Rn', 'Fr', 'Ra', 'Ac', 'Th',
    'Pa', 'U', 'Np', 'Pu', 'Am', 'Cm', 'Bk', 'Cf', 'Es', 'Fm',
    'Md', 'No', 'Lr', 'Rf', 'Db', 'Sg', 'Bh', 'Hs', 'Mt', 'Ds',
    'Rg', 'Cn', 'Nh', 'Fl', 'Mc', 'Lv', 'Ts', 'Og',
)


def get_hints(data, thresholds):
    ecut_keys = sorted(
        [k for k in data if k.startswith("ecut-")],
        key=lambda x: int(x.split("-")[1]),
    )

    ecut = np.array([int(k.split("-")[1]) for k in ecut_keys])
    energy = np.array([data[k]["energy"] for k in ecut_keys])

    ref_energy = energy[-1]
    delta = energy - ref_energy
    abs_delta = np.abs(delta)

    conv_ecut = {}
    for label, thr in thresholds.items():
        conv_idx = None
        for i in range(len(abs_delta)):
            if np.all(abs_delta[i:] * 1e3 < thr):
                conv_idx = i
                break
        conv_ecut[label] = ecut[conv_idx] if conv_idx is not None else None
    return conv_ecut


def get_eos_hints(data, thresholds):
    try:
        atom_num = data["num_of_atoms"]
    except KeyError:
        print("num_of_atoms is missing, try use 1")
        atom_num = 1

    ecut_keys = sorted(
        [k for k in data if k.startswith("ecut-")],
        key=lambda x: float(x.split("-")[1]),
    )
    ecut = []
    delta1 = []
    for k in ecut_keys:
        if not isinstance(data[k]["delta1"], float):
            delta = data[k]["delta/natoms"]
            ref_v0_b0_b1 = data.get("reference_ae_V0_B0_B1", None)
            if ref_v0_b0_b1 is None:
                continue
            v0_b0_b1 = data[k]["v0_b0_b1"]
            v0 = v0_b0_b1[0]
            b0 = v0_b0_b1[1]

            v0_ref, b0_ref = ref_v0_b0_b1[:2]

            tmp = delta * (v0_ref * b0_ref) / (v0 * b0)
            delta1.append(tmp / atom_num)
        else:
            delta1.append(data[k]["delta1"]/atom_num)
        ecut.append(float(k.split("-")[1]))

    ecut = np.array(ecut)
    delta1 = np.array(delta1)

    ref_delta1 = delta1[-1]
    delta = delta1 - ref_delta1
    abs_delta = np.abs(delta)

    conv_ecut = {}

    for label, thr in thresholds.items():
        conv_idx = None
        for i in range(len(abs_delta)):
            if np.all(abs_delta[i:] < thr):
                conv_idx = i
                break
        conv_ecut[label] = ecut[conv_idx] if conv_idx is not None else None
    print(conv_ecut)
    return conv_ecut


if __name__ == "__main__":
    etot_test_path = "/home/wjing/PycharmProjects/pseudos_generation/ONCVPSP-PBE-SR-PDv0.6/hints"
    delta1_test_path = "/home/wjing/PycharmProjects/pseudos_generation/ONCVPSP-PBE-SR-PDv0.6/delta"
    etot_thresholds = {
        # meV/atom
        "low": 10.0,
        "normal": 5.0,
        "high": 2.0,
    }
    delta1_thresholds = {
        # meV/atom
        "low": 0.05,
        "normal": 0.025,
        "high": 0.0125,
    }

    hints = {}
    for element in ATOMIC_SYMBOLS:
        etot_file = f'{element}.txt'
        etot_file = os.path.join(etot_test_path, etot_file)
        with open(etot_file, "r+") as fp:
            etot_results = json.load(fp)
        etot_hints = get_hints(etot_results, etot_thresholds)

        delta1_file = f'{element}-eos_converge_results.json'
        delta1_file = os.path.join(delta1_test_path, delta1_file)
        with open(delta1_file, 'r+') as fp:
            delta1_results = json.load(fp)
        delta1_hints = get_eos_hints(delta1_results, delta1_thresholds)

        tmp = {'low': max(etot_hints['low'], delta1_hints['low']),
               'normal': max(etot_hints['normal'], delta1_hints['normal']),
               'high': max(etot_hints['high'], delta1_hints['high'])}

        print(tmp)
