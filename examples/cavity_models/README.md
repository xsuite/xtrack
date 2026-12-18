# RF cavity models

These examples use the experimental RF models of `Cavity`,
`MagnetOverlappedCavity` and `FieldExpansionCavity`. Their interfaces may
change. Each script runs on its own.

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

## Conventions

Momentum is in eV/c, voltage in V, frequency in Hz and phase in rad. In the
constant-speed, on-axis limit at the field's calibration speed, the integrated
gain in eV is `abs(q0) * charge_ratio * voltage * sin(phase)` for zero entrance
zeta and relative phase. For absolute time, add `2*pi*frequency` times the
absolute arrival time at the parent entrance to `phase`. Thus pi/2 is the
crest for `charge_ratio=1` at the calibration speed with relative phase, not
necessarily at other speeds or with substantial acceleration. `phase` specifies
the integrated gain, not the local RF phase at the cavity centre; `voltage` is
not a peak field. The calibration speed is c for `n_cells=0`, the synchronous
speed capped at c for pi-mode cells, and `calibration_beta * c` for
`FieldExpansionCavity`. Inside a solenoid `px` and `py` are canonical.

Set `knl`, `ksl` and `ks` on either overlap element to track static fields
alongside the RF field. The strengths describe uniform fields along the
parent, with multipoles integrated over its length. The magnetic face flags
`edge_entry_active` and `edge_exit_active` are independent of the RF flags.

The neutral-particle limit of the RF models is an exact drift, neglecting any
intrinsic magnetic moment. A neutral reference (`q0=0`) cannot define nonzero
normalized static-field strengths. A neutral particle with a charged reference
can track with `charge_ratio=chi=0` and an explicit delta, but that encoding
does not define an independent mass ratio for physical-energy properties.

## Choosing a model

- For `Cavity` and `MagnetOverlappedCavity`, `'adaptive'` and the other
  longitudinal models apply only the RF energy kick, not the transverse RF
  force. They are the right choice where that force is negligible, as in most
  rings, and the fastest.
- `'_phase-resolved'` integrates the phase-dependent motion in the radially
  expanded field, its faces included. It is the only model with `radial_order`
  and the only one for `FieldExpansionCavity` (including its `'adaptive'` alias).
- `'_phase-averaged'` averages over the RF phase; it holds while the energy
  changes little per cell.
- `'_phase-resolved-paraxial'` keeps the field to second order in the offset.
- `'_phase-resolved-frozen'` follows one travelling wave moving with the
  nominal accelerating reference particle and uses that trajectory's delay
  at each kick, rather than the original RF wave. It is a near-axis model
  and needs `counter_wave_amplitude=0` and `n_cells=0`.

The body field series is truncated in the transverse offset. In the
phase-resolved model the hard RF face is the symplectic flow of the
first-order fringe generator: it reproduces the
first-order hard-fringe limit, not the exact map of an arbitrary-strength
physical fringe. The derivation and the smooth-fringe reference are in
[lorentz_reference.py](../../xtrack/_temp/lorentz_reference.py).
`FieldExpansionCavity` evaluates its face maps from the harmonic sum. Its
optional field table is used in the body.

`n_cells` sets the field's pi-mode cells; `num_kicks` sets the integration
steps. Check convergence in `radial_order` (where available) for large radial
offsets, and in `num_kicks` for strong acceleration, low-beta phase slip and
strong static fields. The automatic cell count is a reference-based estimate,
not an accuracy guarantee or an acceptance cut. Its phase-slip
estimate for the non-frozen models assumes 95% of the reference momentum at
entrance and the absolute nominal crest deceleration, with a lower bound of
25% of the reference momentum. Set `num_kicks` explicitly for large transverse
slopes, trajectories far from the reference, or close to stopping.
The phase-resolved model uses Gauss--Legendre collocation. Two-stage
`'_gauss-4'`, three-stage `'_gauss-6'` and four-stage
`'_gauss-8'` are fourth, sixth and eighth order. `'yoshida-6'` and
`'yoshida-8'` compose the fourth-order rule. The default `'adaptive'` uses
the sixth-order rule. If `num_kicks=0`, it uses 12 integration cells per
estimated half wavelength and at least 48 cells. The explicit integrators
use 16 per estimated half wavelength and at least 64 cells. A positive
`num_kicks` sets the mesh for any integrator.
The Gauss maps are symmetric on a converged fixed mesh. A nonconverged cell
is not silently subdivided to rescue the track. A mesh may
converge in only one direction, so check both tracking directions when
backtracking and refine `num_kicks` if necessary.
An RF-model failure with state -61 (`XT_RF_MODEL_NOT_SUPPORTED`) indicates
invalid settings, a domain limitation or numerical nonconvergence, not proof
that the particle physically stopped in the field.
Thick slices are observation planes in the parent's field and add no faces;
rounding the cell count for each slice and the frozen nominal-delay approximation
can change the integration error. Thin slicing is not supported for the field
models. A line reversed by the MAD-X loader reverses these cavities, the field
then being read from the exit and the entry and exit active flags exchanged.

## Radiation

Mean radiation uses the coherent Lienard power of the total RF and static
Lorentz force, integrated over the body; the hard faces do not radiate.
Resolve both RF phase and variation of the orbit in the static fields. The
reduced maps may have an accurate static body orbit without resolving its
radiation integral. Their automatic mesh accounts for linear static-field
phase advance when RF, radiation or spin is active, even at zero RF voltage.
In particular check `num_kicks` convergence with strong nonlinear multipoles
and away from the reference momentum. At very small mean losses, the
cumulative radiated energy in the element-by-element monitor need not equal the
difference of two floating-point absolute beam energies. Recoil and orbit
differences are limited by the precision of the tracked coordinates.

RF quantum and quantum-kick radiation use the local synchrotron spectrum of
the total transverse Lorentz force, with the magnets' equivalent magnetic-field
cutoff of 1e-4 T. Its validity requires approximately constant curvature over
the formation length rho/gamma; it does not describe the weak periodic RF
photon spectrum. The longitudinal Lienard loss is deterministic in all modes
and is not recorded as photons. The mean model includes the full transverse
loss even below the photon cutoff. Recoil is collinear (an additional
approximation, particularly at low gamma); the full photon angular distribution
and transverse angular diffusion are not modelled. Twiss
`radiation_analysis=True` includes the tracked energy loss and damping but
omits quantum excitation in field-based RF cavities, including their
static overlap when the RF is powered. This can underestimate equilibrium
emittances and energy spread when cavity excitation is significant. With
RF off, MagnetOverlappedCavity uses the conventional magnetic excitation
estimate. The conventional `radiation_integrals=True`
and `polarization_analysis=True` estimates use magnetic formulae and
element-averaged trajectory curvature, including the RF deflections. Thick
slicing resolves body curvature as for a wiggler, but hard-face impulses can
enter the endpoint curvature estimate. These estimates omit longitudinal
electric-field loss; use `radiation_analysis=True` for the tracked energy loss
and damping. The same-as-reference radiation kick and scale modes require
serial CPU tracking and a common integration cell count
for all particles. Set `num_kicks` explicitly if the automatic counts differ.
Example 007 uses separate configurations for coherent mean loss and the
supported quantum spectra.

## Polynomial maps

Example 008 demonstrates CPU coordinate maps in the six phase-space variables.
For fixed-frequency absolute-time maps, standalone TPSA tracking preserves the
longitudinal position between elements. Use a `Line` when harmonic frequencies
or an open solenoid's vector-potential metadata are needed.
Radiation and spin TPSA maps are not supported by these examples, nor arbitrary
promotion of element parameters. GPU tracking of the RF models has not yet been
validated.

## Data and requirements

[data/illustrative_profile.dat](data/README.md) is a synthetic cos^4 profile
made for these examples. 008 needs `madng_tpsa`.
