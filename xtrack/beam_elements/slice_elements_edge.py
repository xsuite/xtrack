import xobjects as xo
import numpy as np

from ..general import _pkg_root
from ..base_element import BeamElement
from .slice_base import (
    _SliceBase, COMMON_SLICE_XO_FIELDS,
    _raise_if_parent_has_transverse_rotation,
)
from .bend import Bend
from .dipole_edge import DipoleEdge
from .magnet_overlapped_cavity import MagnetOverlappedCavity
from .marker import Marker
from .multipole_edge import MultipoleEdge
from .octupole import Octupole
from .quadrupole import Quadrupole
from .rbend import RBend
from .sextupole import Sextupole
from .uniform_solenoid import UniformSolenoid

def _parent_total_kn_ks(parent):
    if parent.length == 0:
        raise ValueError(
            'Equivalent edge elements need a parent with non-zero length.')
    knl, ksl = parent.get_total_knl_ksl()
    return knl / parent.length, ksl / parent.length

def _parent_total_kn_ks_for_multipole_edge(parent):
    kn, ks = _parent_total_kn_ks(parent)
    kn[0] = 0
    ks[0] = 0
    return kn, ks


class _ThinSliceEdgeBase(_SliceBase):

    rot_and_shift_from_parent = True
    allow_loss_refinement = False
    isthick=False
    _inherit_strengths = False

class ThinSliceBendEntry(_ThinSliceEdgeBase, BeamElement):

    _xofields = {'_parent': xo.Ref(Bend), **COMMON_SLICE_XO_FIELDS}

    _extra_c_sources = [
        _pkg_root.joinpath('headers/constants.h'),
        _pkg_root.joinpath('beam_elements/elements_src/track_dipole_edge_nonlinear.h'),
        '#include "xtrack/beam_elements/elements_src/thin_slice_bend_entry.h"'
    ]

    def get_equivalent_element(self):

        _raise_if_parent_has_transverse_rotation(self._parent)

        if self._parent.edge_entry_active:
            kn, _ = _parent_total_kn_ks(self._parent)
            return DipoleEdge(
                k=kn[0],
                e1=self._parent.edge_entry_angle,
                e1_fd=self._parent.edge_entry_angle_fdown,
                hgap=self._parent.edge_entry_hgap,
                fint=self._parent.edge_entry_fint,
                model=self._parent.edge_entry_model,
                side='entry',
                shift_x=self._parent.shift_x,
                shift_y=self._parent.shift_y,
                shift_s=self._parent.shift_s,
                rot_s_rad=self._parent.rot_s_rad,
                _buffer=self._buffer
            )
        else:
            return Marker(_buffer=self._buffer)

class ThinSliceBendExit(_ThinSliceEdgeBase, BeamElement):

    _xofields = {'_parent': xo.Ref(Bend), **COMMON_SLICE_XO_FIELDS}

    _extra_c_sources = [
        '#include "xtrack/beam_elements/elements_src/thin_slice_bend_exit.h"'
    ]

    def get_equivalent_element(self):

        _raise_if_parent_has_transverse_rotation(self._parent)

        if self._parent.edge_exit_active:
            kn, _ = _parent_total_kn_ks(self._parent)
            return DipoleEdge(
                k=kn[0],
                e1=self._parent.edge_exit_angle,
                e1_fd=self._parent.edge_exit_angle_fdown,
                hgap=self._parent.edge_exit_hgap,
                fint=self._parent.edge_exit_fint,
                model=self._parent.edge_exit_model,
                delta_taper=self.delta_taper,
                side='exit',
                shift_x=self._parent.shift_x,
                shift_y=self._parent.shift_y,
                shift_s=self._parent.shift_s,
                rot_s_rad=self._parent.rot_s_rad,
                _buffer=self._buffer
            )
        else:
            return Marker(_buffer=self._buffer)

class ThinSliceQuadrupoleEntry(_ThinSliceEdgeBase, BeamElement):

    _xofields = {'_parent': xo.Ref(Quadrupole), **COMMON_SLICE_XO_FIELDS}

    _extra_c_sources = [
        '#include "xtrack/beam_elements/elements_src/thin_slice_quadrupole_entry.h"'
    ]

    def get_equivalent_element(self):
        _raise_if_parent_has_transverse_rotation(self._parent)

        if self._parent.edge_entry_active:
            kn, ks = _parent_total_kn_ks_for_multipole_edge(self._parent)
            return MultipoleEdge(
                kn=kn,
                ks=ks,
                is_exit=False,
                shift_x=self._parent.shift_x,
                shift_y=self._parent.shift_y,
                shift_s=self._parent.shift_s,
                rot_s_rad=self._parent.rot_s_rad,
                _buffer=self._buffer
            )
        else:
            return Marker(_buffer=self._buffer)

class ThinSliceQuadrupoleExit(_ThinSliceEdgeBase, BeamElement):

    _xofields = {'_parent': xo.Ref(Quadrupole), **COMMON_SLICE_XO_FIELDS}

    _extra_c_sources = [
        '#include "xtrack/beam_elements/elements_src/thin_slice_quadrupole_exit.h"'
    ]

    def get_equivalent_element(self):
        _raise_if_parent_has_transverse_rotation(self._parent)

        if self._parent.edge_exit_active:
            kn, ks = _parent_total_kn_ks_for_multipole_edge(self._parent)
            return MultipoleEdge(
                kn=kn,
                ks=ks,
                is_exit=True,
                shift_x=self._parent.shift_x,
                shift_y=self._parent.shift_y,
                shift_s=self._parent.shift_s,
                rot_s_rad=self._parent.rot_s_rad,
                _buffer=self._buffer
            )
        else:
            return Marker(_buffer=self._buffer)

class ThinSliceSextupoleEntry(_ThinSliceEdgeBase, BeamElement):

    _xofields = {'_parent': xo.Ref(Sextupole), **COMMON_SLICE_XO_FIELDS}

    _extra_c_sources = [
        '#include "xtrack/beam_elements/elements_src/thin_slice_sextupole_entry.h"'
    ]

    def get_equivalent_element(self):
        _raise_if_parent_has_transverse_rotation(self._parent)

        if self._parent.edge_entry_active:
            kn, ks = _parent_total_kn_ks_for_multipole_edge(self._parent)
            return MultipoleEdge(
                kn=kn,
                ks=ks,
                is_exit=False,
                shift_x=self._parent.shift_x,
                shift_y=self._parent.shift_y,
                shift_s=self._parent.shift_s,
                rot_s_rad=self._parent.rot_s_rad,
                _buffer=self._buffer
            )
        else:
            return Marker(_buffer=self._buffer)

class ThinSliceSextupoleExit(_ThinSliceEdgeBase, BeamElement):

    _xofields = {'_parent': xo.Ref(Sextupole), **COMMON_SLICE_XO_FIELDS}

    _extra_c_sources = [
        '#include "xtrack/beam_elements/elements_src/thin_slice_sextupole_exit.h"'
    ]

    def get_equivalent_element(self):
        _raise_if_parent_has_transverse_rotation(self._parent)

        if self._parent.edge_exit_active:
            kn, ks = _parent_total_kn_ks_for_multipole_edge(self._parent)
            return MultipoleEdge(
                kn=kn,
                ks=ks,
                is_exit=True,
                shift_x=self._parent.shift_x,
                shift_y=self._parent.shift_y,
                shift_s=self._parent.shift_s,
                rot_s_rad=self._parent.rot_s_rad,
                _buffer=self._buffer
            )
        else:
            return Marker(_buffer=self._buffer)

class ThinSliceOctupoleEntry(_ThinSliceEdgeBase, BeamElement):

    _xofields = {'_parent': xo.Ref(Octupole), **COMMON_SLICE_XO_FIELDS}

    _extra_c_sources = [
        '#include "xtrack/beam_elements/elements_src/thin_slice_octupole_entry.h"'
    ]

    def get_equivalent_element(self):
        _raise_if_parent_has_transverse_rotation(self._parent)

        if self._parent.edge_entry_active:
            kn, ks = _parent_total_kn_ks_for_multipole_edge(self._parent)
            return MultipoleEdge(
                kn=kn,
                ks=ks,
                is_exit=False,
                shift_x=self._parent.shift_x,
                shift_y=self._parent.shift_y,
                shift_s=self._parent.shift_s,
                rot_s_rad=self._parent.rot_s_rad,
                _buffer=self._buffer
            )
        else:
            return Marker(_buffer=self._buffer)

class ThinSliceOctupoleExit(_ThinSliceEdgeBase, BeamElement):

    _xofields = {'_parent': xo.Ref(Octupole), **COMMON_SLICE_XO_FIELDS}

    _extra_c_sources = [
        '#include "xtrack/beam_elements/elements_src/thin_slice_octupole_exit.h"'
    ]

    def get_equivalent_element(self):
        _raise_if_parent_has_transverse_rotation(self._parent)

        if self._parent.edge_exit_active:
            kn, ks = _parent_total_kn_ks_for_multipole_edge(self._parent)
            return MultipoleEdge(
                kn=kn,
                ks=ks,
                is_exit=True,
                shift_x=self._parent.shift_x,
                shift_y=self._parent.shift_y,
                shift_s=self._parent.shift_s,
                rot_s_rad=self._parent.rot_s_rad,
                _buffer=self._buffer
            )
        else:
            return Marker(_buffer=self._buffer)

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

    def get_equivalent_element(self):

        _raise_if_parent_has_transverse_rotation(self._parent)

        if self._parent.rbend_model == "straight-body":
            return self # No replacement possible (not yet supported), element
                        # left where it is

        if self._parent.edge_entry_active:
            kn, _ = _parent_total_kn_ks(self._parent)
            return DipoleEdge(
                k=kn[0],
                e1=self._parent.edge_entry_angle + self._parent.angle / 2,
                e1_fd=self._parent.edge_entry_angle_fdown,
                hgap=self._parent.edge_entry_hgap,
                fint=self._parent.edge_entry_fint,
                model=self._parent.edge_entry_model,
                side='entry',
                shift_x=self._parent.shift_x,
                shift_y=self._parent.shift_y,
                shift_s=self._parent.shift_s,
                rot_s_rad=self._parent.rot_s_rad,
                _buffer=self._buffer
            )
        else:
            return Marker(_buffer=self._buffer)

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

    def get_equivalent_element(self):

        _raise_if_parent_has_transverse_rotation(self._parent)

        if self._parent.rbend_model == "straight-body":
            return self # No replacement possible (not yet supported), element
                        # left where it is

        if self._parent.edge_exit_active:
            kn, _ = _parent_total_kn_ks(self._parent)
            return DipoleEdge(
                k=kn[0],
                e1=self._parent.edge_exit_angle + self._parent.angle / 2,
                e1_fd=self._parent.edge_exit_angle_fdown,
                hgap=self._parent.edge_exit_hgap,
                fint=self._parent.edge_exit_fint,
                model=self._parent.edge_exit_model,
                side='exit',
                shift_x=self._parent.shift_x,
                shift_y=self._parent.shift_y,
                shift_s=self._parent.shift_s,
                rot_s_rad=self._parent.rot_s_rad,
                _buffer=self._buffer
            )
        else:
            return Marker(_buffer=self._buffer)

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
