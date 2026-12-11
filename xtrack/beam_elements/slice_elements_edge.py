import xobjects as xo
import numpy as np

from ..base_element import BeamElement
from .slice_base import _SliceBase, COMMON_SLICE_XO_FIELDS
from .bend import Bend
from .magnet_overlapped_cavity import MagnetOverlappedCavity
from .octupole import Octupole
from .quadrupole import Quadrupole
from .rbend import RBend
from .sextupole import Sextupole
from .uniform_solenoid import UniformSolenoid


class _ThinSliceEdgeBase(_SliceBase):

    rot_and_shift_from_parent = True
    allow_loss_refinement = False
    isthick = False
    _inherit_strengths = False

class ThinSliceBendEntry(_ThinSliceEdgeBase, BeamElement):

    _xofields = {'_parent': xo.Ref(Bend), **COMMON_SLICE_XO_FIELDS}

    _extra_c_sources = [
        '#include "xtrack/beam_elements/elements_src/thin_slice_bend_entry.h"'
    ]


class ThinSliceBendExit(_ThinSliceEdgeBase, BeamElement):

    _xofields = {'_parent': xo.Ref(Bend), **COMMON_SLICE_XO_FIELDS}

    _extra_c_sources = [
        '#include "xtrack/beam_elements/elements_src/thin_slice_bend_exit.h"'
    ]


class ThinSliceQuadrupoleEntry(_ThinSliceEdgeBase, BeamElement):

    _xofields = {'_parent': xo.Ref(Quadrupole), **COMMON_SLICE_XO_FIELDS}

    _extra_c_sources = [
        '#include "xtrack/beam_elements/elements_src/thin_slice_quadrupole_entry.h"'
    ]


class ThinSliceQuadrupoleExit(_ThinSliceEdgeBase, BeamElement):

    _xofields = {'_parent': xo.Ref(Quadrupole), **COMMON_SLICE_XO_FIELDS}

    _extra_c_sources = [
        '#include "xtrack/beam_elements/elements_src/thin_slice_quadrupole_exit.h"'
    ]


class ThinSliceSextupoleEntry(_ThinSliceEdgeBase, BeamElement):

    _xofields = {'_parent': xo.Ref(Sextupole), **COMMON_SLICE_XO_FIELDS}

    _extra_c_sources = [
        '#include "xtrack/beam_elements/elements_src/thin_slice_sextupole_entry.h"'
    ]


class ThinSliceSextupoleExit(_ThinSliceEdgeBase, BeamElement):

    _xofields = {'_parent': xo.Ref(Sextupole), **COMMON_SLICE_XO_FIELDS}

    _extra_c_sources = [
        '#include "xtrack/beam_elements/elements_src/thin_slice_sextupole_exit.h"'
    ]


class ThinSliceOctupoleEntry(_ThinSliceEdgeBase, BeamElement):

    _xofields = {'_parent': xo.Ref(Octupole), **COMMON_SLICE_XO_FIELDS}

    _extra_c_sources = [
        '#include "xtrack/beam_elements/elements_src/thin_slice_octupole_entry.h"'
    ]


class ThinSliceOctupoleExit(_ThinSliceEdgeBase, BeamElement):

    _xofields = {'_parent': xo.Ref(Octupole), **COMMON_SLICE_XO_FIELDS}

    _extra_c_sources = [
        '#include "xtrack/beam_elements/elements_src/thin_slice_octupole_exit.h"'
    ]


class ThinSliceUniformSolenoidEntry(_ThinSliceEdgeBase, BeamElement):

    _xofields = {'_parent': xo.Ref(UniformSolenoid), **COMMON_SLICE_XO_FIELDS}

    _extra_c_sources = [
        '#include "xtrack/beam_elements/elements_src/thin_slice_uniform_solenoid_entry.h"'
    ]


class ThinSliceUniformSolenoidExit(_ThinSliceEdgeBase, BeamElement):

    _xofields = {'_parent': xo.Ref(UniformSolenoid), **COMMON_SLICE_XO_FIELDS}

    _extra_c_sources = [
        '#include "xtrack/beam_elements/elements_src/thin_slice_uniform_solenoid_exit.h"'
    ]

class ThinSliceRBendEntry(_ThinSliceEdgeBase, BeamElement):

    _xofields = {'_parent': xo.Ref(RBend), **COMMON_SLICE_XO_FIELDS}

    _extra_c_sources = [
        '#include "xtrack/beam_elements/elements_src/thin_slice_rbend_entry.h"'
    ]


    def _survey_start_end_elem(
            self,
            XYZ_ref_start,
            E_ref_start,
            XYZ_ref_end,
            E_ref_end,
    ):
        from ..survey.misalignment_survey import get_misaligned_element_survey

        (
            XYZ_elem_start,
            E_elem_start,
            XYZ_elem_end,
            E_elem_end,
        ) = get_misaligned_element_survey(
            self,
            XYZ_ref_start,
            E_ref_start,
            XYZ_ref_end,
            E_ref_end,
        )
        if self._parent.rbend_model != 'straight-body':
            return (
                XYZ_elem_start,
                E_elem_start,
                XYZ_elem_end,
                E_elem_end,
            )

        # The reference survey already applies the RBend entry map between
        # XYZ_ref_start and XYZ_ref_end. Therefore the generic physical exit
        # frame is the body-side frame; applying the parent entry transform
        # here would move it a second time.
        XYZ_body = XYZ_elem_end
        E_body = E_elem_end
        return XYZ_body, E_body, XYZ_body.copy(), E_body.copy()

    def track_frame(self, frame, backtrack=False):

        if self._parent.rbend_model == "straight-body":
            if backtrack:
                if abs(self._parent.angle) > 1e-10:  # avoid numerical issues
                    frame.translate_x(
                        self._parent._x0_in
                        * np.cos(self._parent.rot_s_rad))
                    frame.translate_y(
                        self._parent._x0_in
                        * np.sin(self._parent.rot_s_rad))
                frame.arc(
                    angle=-self._parent._angle_in,
                    tilt=self._parent.rot_s_rad,
                )
            else:
                frame.arc(
                    angle=self._parent._angle_in,
                    tilt=self._parent.rot_s_rad,
                )
                if abs(self._parent.angle) > 1e-10:  # avoid numerical issues
                    frame.translate_x(
                        -self._parent._x0_in
                        * np.cos(self._parent.rot_s_rad))
                    frame.translate_y(
                        -self._parent._x0_in
                        * np.sin(self._parent.rot_s_rad))

class ThinSliceRBendExit(_ThinSliceEdgeBase, BeamElement):

    _xofields = {'_parent': xo.Ref(RBend), **COMMON_SLICE_XO_FIELDS}

    _extra_c_sources = [
        '#include "xtrack/beam_elements/elements_src/thin_slice_rbend_exit.h"'
    ]


    def _survey_start_end_elem(
            self,
            XYZ_ref_start,
            E_ref_start,
            XYZ_ref_end,
            E_ref_end,
    ):
        from ..survey.misalignment_survey import get_misaligned_element_survey

        (
            XYZ_elem_start,
            E_elem_start,
            XYZ_elem_end,
            E_elem_end,
        ) = get_misaligned_element_survey(
            self,
            XYZ_ref_start,
            E_ref_start,
            XYZ_ref_end,
            E_ref_end,
        )
        if self._parent.rbend_model != 'straight-body':
            return (
                XYZ_elem_start,
                E_elem_start,
                XYZ_elem_end,
                E_elem_end,
            )

        # The generic physical entrance frame is already on the body side of
        # the exit map. Collapse the zero-length edge slice onto that frame.
        XYZ_body = XYZ_elem_start
        E_body = E_elem_start
        return XYZ_body.copy(), E_body.copy(), XYZ_body, E_body

    def track_frame(self, frame, backtrack=False):

        if self._parent.rbend_model == "straight-body":
            if backtrack:
                frame.arc(
                    angle=-self._parent._angle_out,
                    tilt=self._parent.rot_s_rad,
                )
                if abs(self._parent.angle) > 1e-10:  # avoid numerical issues
                    frame.translate_x(
                        -self._parent._x0_out
                        * np.cos(self._parent.rot_s_rad))
                    frame.translate_y(
                        -self._parent._x0_out
                        * np.sin(self._parent.rot_s_rad))
            else:
                if abs(self._parent.angle) > 1e-10:  # avoid numerical issues
                    frame.translate_x(
                        self._parent._x0_out
                        * np.cos(self._parent.rot_s_rad))
                    frame.translate_y(
                        self._parent._x0_out
                        * np.sin(self._parent.rot_s_rad))
                frame.arc(
                    angle=self._parent._angle_out,
                    tilt=self._parent.rot_s_rad,
                )


class ThinSliceMagnetOverlappedCavityEntry(_ThinSliceEdgeBase, BeamElement):
    """The entry face of the static fields."""

    _xofields = {'_parent': xo.Ref(MagnetOverlappedCavity), **COMMON_SLICE_XO_FIELDS}

    _extra_c_sources = [
        '#include "xtrack/beam_elements/elements_src/thin_slice_magnet_overlapped_cavity_entry.h"'
    ]


class ThinSliceMagnetOverlappedCavityExit(_ThinSliceEdgeBase, BeamElement):
    """The exit face of the static fields."""

    _xofields = {
        '_parent': xo.Ref(MagnetOverlappedCavity),
        **COMMON_SLICE_XO_FIELDS,
        '_slice_offset_fraction': xo.Float64,
    }
    del _xofields['slice_offset']

    _extra_c_sources = [
        '#include "xtrack/beam_elements/elements_src/thin_slice_magnet_overlapped_cavity_exit.h"'
    ]

    def __init__(self, slice_offset=None, **kwargs):
        if slice_offset is not None:
            parent = kwargs['_parent']
            kwargs['_slice_offset_fraction'] = slice_offset / parent.length if parent.length else 1.
        super().__init__(**kwargs)

    @property
    def slice_offset(self):
        return self._slice_offset_fraction * self._parent.length

    @slice_offset.setter
    def slice_offset(self, value):
        self._slice_offset_fraction = value / self._parent.length if self._parent.length else 1.
