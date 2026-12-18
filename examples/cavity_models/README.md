# RF cavity models

These examples use the experimental RF models of `Cavity`,
`MagnetOverlappedCavity` and `FieldExpansionCavity`. Each script runs
independently with Xtrack and Matplotlib. Phases are in radians,
frequencies in hertz and voltages in volts.

| Example | Lesson |
| --- | --- |
| [001_cavity_models.py](001_cavity_models.py) | Travelling and standing waves, the choice of model, thick slices |
| [002_rf_field_configuration.py](002_rf_field_configuration.py) | Partial reflection, the RF phase, cell synchronism |
| [003_accelerating_linac.py](003_accelerating_linac.py) | Fixed and increasing reference momentum, optics of an accelerating line |
| [004_magnet_overlapped_cavity.py](004_magnet_overlapped_cavity.py) | An RF field overlapping a quadrupole or a solenoid |
| [005_field_expansion_cavity.py](005_field_expansion_cavity.py) | A sampled field profile against the ideal two-wave cavity |
| [006_cavity_spin.py](006_cavity_spin.py) | Spin through the RF field, with and without a solenoid |
| [007_cavity_radiation.py](007_cavity_radiation.py) | Radiation of the RF and static fields: mean losses and photons |
| [008_cavity_tpsa.py](008_cavity_tpsa.py) | Polynomial maps of a cavity |

`001` sends the same 20 MeV/c electron bunch through travelling and
standing waves at 1 MV. The field sketches show how the wave patterns
move. An entrance-offset scan compares the longitudinal kick and the
field maps against the phase-resolved standing-wave result. A separate
travelling-wave run compares the frozen map, and the last run reports
exit differences between whole and thick-sliced cavities.

`002` varies the reflected-wave amplitude to show how it changes the
axial field envelope, with each curve normalized to unit peak amplitude.
An electron phase scan compares the tracked gain with the calibrated
sinusoid. A separate proton speed scan uses three π-mode cells at 1 kV
to show how the gain depends on forward-wave phase slip.

`003` tracks 100 MeV/c electrons through the same three-cavity linac
with fixed and updated reference momentum. The updated line uses an
on-axis pilot to set `ReferenceEnergyIncrease` and rescales the normalized
quadrupole strengths to preserve their physical gradients. The plots
separate physical energy from `p0c` and `delta`. The open Twiss calculation
also shows how the reference choice affects the reported beta functions.

`004` compares RF alone, RF with a normal quadrupole and RF with a
solenoid. The same outward-moving 100 MeV/c electron bunch starts each
run. Compare the rms sizes through the line and the transverse
distribution at the common plane 2 m downstream of the cavity.

`005` constructs a field from a synthetic axial profile, retaining
Fourier orders through six. The phase-resolved sampled and ideal
standing-wave cavities have the same rated voltage. Thick slices
show where their energy gain and transverse momentum differ along
the body. [Sample profile](data/illustrative_profile.dat) · [Profile definition](data/README.md)

`006` follows a 100 MeV/c electron launched 1 mm off axis with spin
along x. It compares the same RF field with the overlapping solenoid
off and on. The plots show the spin azimuth and longitudinal component
at thick-slice boundaries, and the script prints the exit spin norm.

`007` tracks 20 GeV/c electrons through RF and quadrupole fields
separately and together. The RF-only voltage scan compares the mean
loss with a voltage-squared guide. The quantum runs compare individual
photon energies, and the backward-wave run also shows total photon
energy per incident electron, including zeros. This case illustrates
the local sampler where the RF force varies within a formation length.

`008` compares first- and third-order Taylor maps with particle
tracking through the same phase-resolved cavity. Only the entrance
`zeta` varies. The script evaluates the map's polynomial for `delta`,
converts it to energy and plots the residual. This example requires
`madng_tpsa`.
