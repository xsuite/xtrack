import xobjects as xo

from ..general import _pkg_root
from ._common import SynchrotronRadiationRecord
from .slice_base import _SliceBase, _ThinSliceHasKnlKsl, COMMON_SLICE_XO_FIELDS
from .bend import Bend
from .cavity import Cavity
from .crab_cavity import CrabCavity
from .magnet_overlapped_cavity import MagnetOverlappedCavity
from .multipole import Multipole
from .octupole import Octupole
from .quadrupole import Quadrupole
from .rbend import RBend
from .sextupole import Sextupole
from ..base_element import BeamElement

class _ThinSliceElementBase(_SliceBase):

    # The element metaclass reads this from direct bases only
    _internal_record_class = SynchrotronRadiationRecord
    rot_and_shift_from_parent = True
    allow_loss_refinement = False
    isthick = False
    _inherit_strengths = True


class ThinSliceQuadrupole(_ThinSliceHasKnlKsl, _ThinSliceElementBase, BeamElement):

    _xofields = {'_parent': xo.Ref(Quadrupole), **COMMON_SLICE_XO_FIELDS}

    _extra_c_sources = [
        _pkg_root.joinpath('beam_elements/elements_src/thin_slice_quadrupole.h'),
    ]


class ThinSliceSextupole(_ThinSliceHasKnlKsl, _ThinSliceElementBase, BeamElement):

    _xofields = {'_parent': xo.Ref(Sextupole), **COMMON_SLICE_XO_FIELDS}

    _extra_c_sources = [
        '#include "xtrack/beam_elements/elements_src/thin_slice_sextupole.h"'
    ]


class ThinSliceOctupole(_ThinSliceHasKnlKsl, _ThinSliceElementBase, BeamElement):

    _xofields = {'_parent': xo.Ref(Octupole), **COMMON_SLICE_XO_FIELDS}

    _extra_c_sources = [
        '#include "xtrack/beam_elements/elements_src/thin_slice_octupole.h"'
    ]


class ThinSliceCavity(_ThinSliceElementBase, BeamElement):

    _xofields = {'_parent': xo.Ref(Cavity), **COMMON_SLICE_XO_FIELDS}

    _extra_c_sources = [
        _pkg_root.joinpath('beam_elements/elements_src/thin_slice_cavity.h'),
    ]

class ThinSliceMagnetOverlappedCavity(_ThinSliceElementBase, BeamElement):
    """The slice carries both the RF and the static kick."""

    _xofields = {'_parent': xo.Ref(MagnetOverlappedCavity), **COMMON_SLICE_XO_FIELDS}

    _extra_c_sources = [
        _pkg_root.joinpath('beam_elements/elements_src/thin_slice_magnet_overlapped_cavity.h'),
    ]


class ThinSliceCrabCavity(_ThinSliceElementBase, BeamElement):

    _xofields = {'_parent': xo.Ref(CrabCavity), **COMMON_SLICE_XO_FIELDS}

    _extra_c_sources = [
        _pkg_root.joinpath('beam_elements/elements_src/thin_slice_crab_cavity.h'),
    ]


class ThinSliceBend(_ThinSliceHasKnlKsl, _ThinSliceElementBase, BeamElement):

    _xofields = {'_parent': xo.Ref(Bend), **COMMON_SLICE_XO_FIELDS}

    _extra_c_sources = [
        '#include "xtrack/beam_elements/elements_src/thin_slice_bend.h"'
    ]


class ThinSliceRBend(_ThinSliceHasKnlKsl, _ThinSliceElementBase, BeamElement):

    _xofields = {'_parent': xo.Ref(RBend), **COMMON_SLICE_XO_FIELDS}

    _extra_c_sources = [
        '#include "xtrack/beam_elements/elements_src/thin_slice_rbend.h"'
    ]

    def has_active_kick(self):
        return self._parent.rbend_model == 'straight-body' or super().has_active_kick()


class ThinSliceMultipole(_ThinSliceHasKnlKsl, _ThinSliceElementBase, BeamElement):

    _xofields = {'_parent': xo.Ref(Multipole), **COMMON_SLICE_XO_FIELDS}

    _extra_c_sources = [
        '#include "xtrack/beam_elements/elements_src/thin_slice_multipole.h"'
    ]
