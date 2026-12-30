"""Unit constants, matching the values used inside each code."""

# CP2K (common/physcon.F, CODATA 2006)
CP2K_BOHR = 0.52917720859  # Angstrom
CP2K_HARTREE = 27.21138386  # eV

# VASP
VASP_RYTOEV = 13.605826
VASP_AUTOA = 0.529177249
#: hbar^2 / 2m in eV Angstrom^2; decides which plane waves are below ENCUT
VASP_HSQDTM = VASP_RYTOEV * VASP_AUTOA * VASP_AUTOA
