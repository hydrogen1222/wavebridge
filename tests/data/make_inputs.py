"""Writes the CP2K inputs of the test data. The results in this folder come from CP2K 2026.2."""
from pathlib import Path

HEAD = """&GLOBAL
  PROJECT {name}
  RUN_TYPE ENERGY
  PRINT_LEVEL LOW
&END GLOBAL
&FORCE_EVAL
  METHOD Quickstep
  &SUBSYS
    &CELL
{cell}
    &END CELL
    &COORD
      SCALED
{atoms}
    &END COORD
    &KIND H
      BASIS_SET TEST-SPDF
      POTENTIAL GTH-PBE-q1
    &END KIND
    &KIND Li
      BASIS_SET TEST-SPDF
      POTENTIAL GTH-PBE-q3
    &END KIND
  &END SUBSYS
  &DFT
    BASIS_SET_FILE_NAME ../BASIS_TEST
    POTENTIAL_FILE_NAME ../POTENTIAL_TEST
{dft}
    &QS
      EPS_DEFAULT 1.0E-13
    &END QS
    &MGRID
      CUTOFF 300
      REL_CUTOFF 50
    &END MGRID
    &XC
      &XC_FUNCTIONAL PBE
      &END XC_FUNCTIONAL
    &END XC
    &SCF
      EPS_SCF 1.0E-7
      SCF_GUESS ATOMIC
      MAX_SCF 100
      &DIAGONALIZATION
      &END DIAGONALIZATION
      &MIXING
        METHOD BROYDEN_MIXING
        ALPHA 0.3
      &END MIXING
    &END SCF
  &END DFT
&END FORCE_EVAL
"""


def write(name, cell, atoms, dft=""):
    Path(name).mkdir(exist_ok=True)
    text = HEAD.format(name=name, dft=dft,
                       cell="\n".join(f"      {k} {' '.join(map(str, v))}" for k, v in zip("ABC", cell)),
                       atoms="\n".join(f"      {e} {' '.join(map(str, x))}" for e, x in atoms))
    Path(name, f"{name}.inp").write_text(text)


if __name__ == "__main__":
    write("skew_gamma", [(4.1, 0, 0), (0.7, 4.3, 0), (-0.5, 0.9, 4.6)],
          [("Li", (0.02, 0.05, 0.03)), ("H", (0.47, 0.08, 0.04)), ("Li", (0.55, 0.52, 0.46)), ("H", (0.07, 0.56, 0.53))])
    write("rocksalt_kpoints", [(0, 2.04, 2.04), (2.04, 0, 2.04), (2.04, 2.04, 0)],
          [("Li", (0, 0, 0)), ("H", (0.5, 0.5, 0.5))],
          "    &KPOINTS\n      SCHEME MONKHORST-PACK 2 2 2\n    &END KPOINTS\n    &PRINT\n      &MO_KP ON\n      &END MO_KP\n    &END PRINT")
    write("radical_uks", [(4.6, 0, 0), (0, 4.8, 0), (0, 0, 5.0)],
          [("H", (0.1, 0.1, 0.1)), ("Li", (0.45, 0.12, 0.08)), ("H", (0.8, 0.55, 0.6))],
          "    UKS\n    MULTIPLICITY 2")
