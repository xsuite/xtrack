# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2021.                 #
# ######################################### #

from functools import partial
from pathlib import Path

import numpy as np
import xobjects as xo
from madng_tpsa import Tpsa, ffi
from xobjects.context import Source
from xobjects.general import Print
from xobjects.hybrid_class import _build_xofields_dict

import xtrack as xt

from .general import _pkg_root
from .internal_record import RecordIdentifier, RecordIndex, generate_get_record
from .magnet_plans import MagnetPlan
from .particles import Particles
from .track_flags import c_header_flag_mapping

_INTERNAL_RECORD_GETTER_SOURCE_NAME = "internal_record_getter"


def _float_to_uint64_bits(value):
    value = np.asarray(value).item()
    return np.array([float(value)], dtype=np.float64).view(np.uint64)[0]


def _uint64_bits_to_float(value):
    return np.array([np.uint64(value)], dtype=np.uint64).view(np.float64)[0]


class FloatOrTpsa(xo.RawUnion):
    """8-byte field storing either double bits or a ``tpsa_t*`` pointer."""

    scalar = xo.Float64
    tpsa = xo.UInt64
    _is_float_or_tpsa = True

    @classmethod
    def _from_buffer(cls, buffer, offset=0, container=None):
        data = buffer.to_bytearray(offset, cls._size)
        bits = np.frombuffer(data, dtype=np.uint64)[0]

        if container is None:
            # Trying to read outside the context of a BeamElement field. This should not normally happen.
            return _uint64_bits_to_float(bits)

        if not getattr(container, "_tpsa_enabled", 0):
            # TPSA disabled, return value as scalar
            return _uint64_bits_to_float(bits)

        ptr = ffi.cast("void*", int(bits))
        descriptor = getattr(container, "_tpsa_descriptor", None)
        if descriptor is None and hasattr(container, "_DressingClass"):
            raise ValueError(
                "Cannot decode a TPSA-enabled FloatOrTpsa field without "
                "the owning beam element"
            )
        return Tpsa.from_ptr(ptr, descriptor=descriptor)


    @classmethod
    def _to_buffer(cls, buffer, offset, value, info=None, container=None):
        if isinstance(value, cls):
            buffer.update_from_xbuffer(offset, value._buffer, value._offset, cls._size)
            return
        if isinstance(value, Tpsa):
            if container is None:
                raise ValueError(
                    "FloatOrTpsa fields can only be initialized from scalars "
                    "without an owning container"
                )
            bits = int(ffi.cast("uintptr_t", value.ptr))
        else:
            bits = int(_float_to_uint64_bits(value))
        data = np.array([bits], dtype=np.uint64).tobytes()
        buffer.update_from_buffer(offset, data)


def _float_or_tpsa_accessor_paths(xostruct):
    paths = []
    seen = set()
    for path in xostruct._gen_data_paths():
        if not getattr(path[-1], "_is_float_or_tpsa", False):
            continue
        field_names = [part.name for part in path if hasattr(part, "name")]
        key = tuple(field_names)
        if key in seen:
            continue
        seen.add(key)
        flag_names = field_names[:-1] + ["_tpsa_enabled"]
        paths.append(("_".join(field_names), "_".join(flag_names)))
    return paths


def _generate_float_or_tpsa_accessors(xostruct):
    paths = _float_or_tpsa_accessor_paths(xostruct)
    if not paths:
        return None

    data_name = xostruct.__name__
    blocks = ['#include "xtrack/headers/track.h"']
    for field_name, flag_name in paths:
        getter = f"{data_name}_get_{field_name}"
        scalar_getter = f"{getter}_scalar"
        tpsa_getter = f"{getter}_tpsa"
        tpsa_enabled_getter = f"{data_name}_get_{flag_name}"
        blocks.append(f"""
#ifndef XTRACK_TPSA_TRACK
GPUFUN double {getter}({data_name} obj) {{
    if ({tpsa_enabled_getter}(obj)) {{
        return xt_float_or_tpsa_get_double({tpsa_getter}(obj), 1);
    }}
    return {scalar_getter}(obj);
}}
#else
GPUFUN xt_float_or_tpsa {getter}({data_name} obj) {{
    uint64_t bits = {tpsa_getter}(obj);
    if ({tpsa_enabled_getter}(obj)) {{
        return xt_float_or_tpsa_get(&bits, 1);
    }}
    return {scalar_getter}(obj);
}}
#endif
""")

    source = Source(
        source="\n".join(blocks),
        name=f"{data_name}_float_or_tpsa_accessors",
    )
    return source


class _FieldOfBeamElement:
    def __init__(self, name, xo_field, base_descriptor):
        self.name = name
        self.xo_field = xo_field
        self.base_descriptor = base_descriptor

    def __get__(self, element, owner=None):
        if element is None:
            return self
        if getattr(element._xobject, "_tpsa_enabled", 0):
            handles = _get_tpsa_handles(element)
            try:
                return handles[self.name]
            except KeyError:
                value = self._read(element)
                handles[self.name] = value
                return value
        return self._read(element)

    def __set__(self, element, value):
        if isinstance(value, Tpsa):
            if not isinstance(element._buffer.context, xo.ContextCpu):
                raise NotImplementedError(
                    "TPSA-enabled beam elements are only supported on CPU contexts")
            if not getattr(element._xobject, "_tpsa_enabled", 0):
                element.enable_tpsa(value.descriptor)
            elif _get_tpsa_descriptor(element) is not value.descriptor:
                raise ValueError("All TPSA fields on an element need to use the same descriptor")
            # The element owns its series. Assignment copies coefficients, not
            # pointers, and subsequent updates retain its native allocation.
            self.__get__(element).copy_from(value)
            _mark_tpsa_fields_changed(element)
            return

        if getattr(element._xobject, "_tpsa_enabled", 0):
            self.__get__(element).copy_from(float(np.asarray(value).item()))
            _mark_tpsa_fields_changed(element)
            return

        # The scalar path neither creates a TPSA nor accesses its native API.
        handles = element.__dict__.get("_tpsa_handles")
        if handles is not None:
            handles.pop(self.name, None)
        self._write(element, float(np.asarray(value).item()))

    def _read(self, element):
        ftype, offset = self.xo_field.get_offset(element._xobject)
        return ftype._from_buffer(
            element._xobject._buffer, offset, container=element)

    def _write(self, element, value):
        ftype, offset = self.xo_field.get_offset(element._xobject)
        ftype._to_buffer(
            element._xobject._buffer, offset, value, container=element)


def _get_tpsa_handles(element):
    handles = element.__dict__.get("_tpsa_handles")
    if handles is None:
        handles = {}
        element.__dict__["_tpsa_handles"] = handles
    return handles


def _get_tpsa_descriptor(element):
    descriptor = element.__dict__.get("_tpsa_descriptor")
    if descriptor is None:
        raise RuntimeError(
            f"{element.__class__.__name__} is TPSA-enabled but has no descriptor"
        )
    return descriptor


def _mark_tpsa_fields_changed(element):
    # Used by KnobParameters to detect assignments while an affine cache is
    # active. Native/scalar coefficient edits through a borrowed field object
    # cannot be intercepted here; those are not supported during an affine match.
    element._tpsa_field_revision = element.__dict__.get("_tpsa_field_revision", 0) + 1


def _tpsa_field_owners(element):
    """Elements whose fields can be read by the element's tracking kernel.

    Slices use their parent's strengths. TrackerData resolves replicas and
    installs the actual parent objects before tracking.
    """
    while element is not None:
        if getattr(element, "_float_or_tpsa_fields", ()):
            yield element
        element = getattr(element, "_parent", None)


def _validate_tpsa_descriptor(element, descriptor, name=None):
    if getattr(element._xobject, "_tpsa_enabled", 0):
        if _get_tpsa_descriptor(element) is not descriptor:
            label = name if name is not None else type(element).__name__
            raise ValueError(
                f"TPSA descriptor mismatch for element {label!r}: "
                f"expected {descriptor}, got {_get_tpsa_descriptor(element)}")


def _handle_per_particle_blocks(sources):

    if isinstance(sources, str):
        sources = (sources, )
        wasstring = True
    else:
        wasstring = False

    out = []
    for ii, ss in enumerate(sources):
        if isinstance(ss, Path):
            with open(ss, 'r') as fid:
                strss = fid.read()
        else:
            strss = ss

        if '//start_per_particle_block' in strss:

            lines = strss.splitlines()
            for ill, ll in enumerate(lines):
                if '//start_per_particle_block' in ll:
                    indent = ll[:len(ll) - len(ll.lstrip())]
                    lines[ill] = f"{indent}START_PER_PARTICLE_BLOCK(part0, part);"
                if '//end_per_particle_block' in ll:
                    indent = ll[:len(ll) - len(ll.lstrip())]
                    lines[ill] = f"{indent}END_PER_PARTICLE_BLOCK;"

            # TODO: this is very dirty, just for check!!!!!
            out.append('\n'.join(lines))
        else:
            out.append(strss)


    if wasstring:
        out = out[0]

    return out


def _generate_track_local_particle_with_transformations(
    element_name,
    allow_rot_and_shift,
    rot_and_shift_from_parent,
    isthick,
    xofields,
    is_thin_slice,
    magnet_plan,
):
    options = {
        'ELEMENT_NAME': element_name,
    }

    if allow_rot_and_shift:
        options['ALLOW_ROT_AND_SHIFT'] = 1

    if rot_and_shift_from_parent:
        options['IS_SLICE'] = 1
        curves_reference_frame = hasattr(xofields['_parent']._reftype, 'h')
    else:
        curves_reference_frame = 'h' in xofields

    if curves_reference_frame:
        options['CURVED'] = 1

    if 'isthick' in xofields:
        options['IS_THICK_DYNAMIC'] = 1
    elif isthick:
        options['IS_THICK'] = 1

    if is_thin_slice and curves_reference_frame:
        options['THIN_SLICE_OF_CURVED_ELEMENT'] = 1

    preamble_lines = []
    epilogue_lines = []

    for flag, value in options.items():
        preamble_lines.append(f'#define {flag} {value}')
        epilogue_lines.append(f'#undef {flag}')

    template = ('track_magnet_element.h' if magnet_plan
                else 'track_local_particle_with_transformations.h')
    source_lines = [
        *preamble_lines,
        f'#include "xtrack/headers/{template}"',
        *epilogue_lines,
    ]
    return '\n'.join(source_lines)


def _generate_slice_offset_getter(element_name):
    # Slices store their offset as a fraction of the parent's length
    data = f'{element_name}Data'
    return f'''
        GPUFUN
        double {data}_get_slice_offset({data} el){{
            return {data}_get__slice_offset_fraction(el)
                * {data}_get__parent_length(el);
        }}
    '''


def _generate_per_particle_kernel_source(
        element_name, kernel_name, local_particle_function_name, additional_args=None):

    if additional_args is None:
        additional_args = []

    argument_declarations = ", ".join(
        f"{' GPUGLMEM' if arg.pointer else ''} {arg.get_c_type()} {arg.name}"
        for arg in additional_args
    )
    if argument_declarations:
        argument_declarations = ", " + argument_declarations

    argument_values = ", ".join(arg.name for arg in additional_args)
    if argument_values:
        argument_values = ", " + argument_values

    return f'''\
#define ELEMENT_NAME {element_name}
#define KERNEL_NAME {kernel_name}
#define LOCAL_PARTICLE_FUNCTION {local_particle_function_name}
#define KERNEL_EXTRA_ARGUMENTS {argument_declarations}
#define KERNEL_EXTRA_ARGUMENT_VALUES {argument_values}

#include "xtrack/headers/per_particle_kernel.h"

#undef KERNEL_EXTRA_ARGUMENT_VALUES
#undef KERNEL_EXTRA_ARGUMENTS
#undef LOCAL_PARTICLE_FUNCTION
#undef KERNEL_NAME
#undef ELEMENT_NAME
'''


def _generate_beam_element_track_kernel_source(
        element_name, scalar_kernel_name, tpsa_kernel_name, uses_magnet_plan=False):
    return f'''\
{'#define MAGNET_PLAN_KERNEL' if uses_magnet_plan else ''}
#define ELEMENT_NAME {element_name}

#ifndef XTRACK_TPSA_TRACK
    #define KERNEL_NAME {scalar_kernel_name}
    #include "xtrack/headers/beam_element_track.h"
#else
    #define KERNEL_NAME {tpsa_kernel_name}
    #include "xtrack/tpsa/headers/beam_element_track.h"
#endif

#undef KERNEL_NAME
#undef ELEMENT_NAME
#undef MAGNET_PLAN_KERNEL
'''


def _transformations_active(beam_element):
    """Return whether the beam element has active rotations or shifts."""
    return beam_element.transformations_active


# Keep the historical spelling so old callers get explicit migration guidance.
def _tranformations_active(beam_element):
    raise RuntimeError(
        '`_tranformations_active` (note spelling mistake) has been removed. '
        'Use `beam_element.transformations_active` instead.')


class MetaBeamElement(xo.MetaHybridClass):

    def __new__(cls, name, bases, data):

        _XoStruct_name = name+'Data'

        data_in = data.copy()
        data = {}

        for bb in bases:
            if bb.__name__ == 'HybridClass':
                continue
            if bb.__name__ == 'BeamElement':
                continue
            for kk, vv in bb.__dict__.items():
                if kk.startswith('__') or kk in data_in.keys():
                    continue
                data[kk] = vv

        # Generated record getters are specific to the owning element class. Do not inherit them.
        if '_extra_c_sources' in data:
            data['_extra_c_sources'] = [
                source for source in data['_extra_c_sources']
                if not (
                    isinstance(source, Source)
                    and source.name == _INTERNAL_RECORD_GETTER_SOURCE_NAME
                )
            ]

        data.update(data_in)

        data['_isthick'] = False
        istk = data.pop('isthick', False)
        if istk in [True, False]:
            data['_isthick'] = istk
        else: # is property
            data['isthick'] = istk

        # Take xofields from data['_xofields'] or from bases
        xofields = _build_xofields_dict(bases, data)

        allow_rot_and_shift = data.get('allow_rot_and_shift', True)

        # For now assume that when there is a parent, the element inherits the parent's transformations
        rot_and_shift_from_parent = False
        if '_parent' in xofields.keys():
            assert 'rot_and_shift_from_parent' in data.keys()
            rot_and_shift_from_parent = data['rot_and_shift_from_parent']

        if allow_rot_and_shift and not rot_and_shift_from_parent:
            xofields['shift_x'] = xo.Field(xo.Float64, 0)
            xofields['shift_y'] = xo.Field(xo.Float64, 0)
            xofields['shift_s'] = xo.Field(xo.Float64, 0)
            xofields['rot_s_rad'] = xo.Field(xo.Float64)
            xofields['rot_x_rad'] = xo.Field(xo.Float64, 0)
            xofields['rot_y_rad'] = xo.Field(xo.Float64, 0)
            xofields['rot_s_rad_no_frame'] = xo.Field(xo.Float64, 0)
            xofields['rot_shift_anchor'] = xo.Field(xo.Float64, 0)

        data = data.copy()
        data['_xofields'] = xofields
        data['_float_or_tpsa_fields'] = tuple(
            nn for nn, tt in xofields.items()
            if getattr(tt, '_is_float_or_tpsa', False)
        )
        if data['_float_or_tpsa_fields']:
            xofields['_tpsa_enabled'] = xo.Field(xo.Int8, default=0)
            skip_in_to_dict = list(data.get('_skip_in_to_dict', ()))
            if '_tpsa_enabled' not in skip_in_to_dict:
                skip_in_to_dict.append('_tpsa_enabled')
            data['_skip_in_to_dict'] = skip_in_to_dict

        depends_on = []
        extra_c_source = [
            _pkg_root.joinpath('headers','constants.h'),
            _pkg_root.joinpath('headers','checks.h'),
            _pkg_root.joinpath('headers','particle_states.h'),
            _pkg_root.joinpath('beam_elements', 'elements_src', 'track_srotation.h'),
            _pkg_root.joinpath('beam_elements', 'elements_src', 'track_drift.h'),
            c_header_flag_mapping
        ]
        kernels = {}

        # Handle internal record
        if '_internal_record_class' in data.keys():
            data['_xofields']['_internal_record_id'] = RecordIdentifier
            # Keep the inherited entries, e.g. the slices' '_parent'
            skip_in_to_dict = data.get('_skip_in_to_dict')
            if skip_in_to_dict is None:
                skip_in_to_dict = []
                for base in bases:
                    if hasattr(base, '_skip_in_to_dict'):
                        skip_in_to_dict = base._skip_in_to_dict
                        break
            data['_skip_in_to_dict'] = [*skip_in_to_dict, '_internal_record_id']

            depends_on.append(RecordIndex)
            depends_on.append(data['_internal_record_class']._XoStruct)
            extra_c_source.append(
                Source(
                    generate_get_record(
                        ele_classname=_XoStruct_name,
                        record_classname=data['_internal_record_class']._XoStruct.__name__,
                    ),
                    name=_INTERNAL_RECORD_GETTER_SOURCE_NAME,
                )
            )

        if '_slice_offset_fraction' in xofields:
            extra_c_source.append(_generate_slice_offset_getter(name))

        # Get user-defined source, dependencies and kernels
        if '_extra_c_sources' in data.keys():
            extra_c_source.extend(data['_extra_c_sources'])

        if '_depends_on' in data.keys():
            depends_on.extend(data['_depends_on'])

        if '_kernels' in data.keys():
            kernels.update(data['_kernels'])

        # Add dependency on Particles class
        depends_on.append(Particles._XoStruct)

        track_kernel_name = None
        track_kernel_name_tpsa = None
        prepare_plan_kernel_name = None
        magnet_plan = data.get('_magnet_plan', False)
        if magnet_plan:
            depends_on.append(MagnetPlan)
        if ('allow_track' not in data.keys() or data['allow_track']):
            extra_c_source.append(
                _generate_track_local_particle_with_transformations(
                    element_name=name,
                    allow_rot_and_shift=(allow_rot_and_shift or rot_and_shift_from_parent),
                    rot_and_shift_from_parent=rot_and_shift_from_parent,
                    isthick=data['_isthick'],
                    xofields=xofields,
                    is_thin_slice=(
                        '_ThinSliceElementBase' in (base.__name__ for base in bases)),
                    # Magnets: a class with `_magnet_plan = True` is tracked
                    # through a MagnetPlan (magnet_plans.py)
                    magnet_plan=magnet_plan,
                )
            )

            track_kernel_name = f'{name}_track_particles'
            track_kernel_name_tpsa = f'{name}_track_tpsa_particles'
            extra_c_source.append(
                _generate_beam_element_track_kernel_source(
                    element_name=name,
                    scalar_kernel_name=track_kernel_name,
                    tpsa_kernel_name=track_kernel_name_tpsa,
                    uses_magnet_plan=magnet_plan,
                )
            )

            # Define scalar track kernel. A magnet is tracked through its plan,
            # prepared by a kernel of its own (track_magnet_element.h)
            plan_args = []
            if magnet_plan:
                plan_args = [xo.Arg(MagnetPlan, name='magnet_plan')]
                prepare_plan_kernel_name = f'{name}_prepare_plan_kernel'
                kernels[prepare_plan_kernel_name] = xo.Kernel(
                    c_name=prepare_plan_kernel_name,
                    args=[
                        xo.Arg(xo.ThisClass, name='el'),
                        xo.Arg(MagnetPlan, name='plan'),
                        xo.Arg(xo.Int8, pointer=True, name="io_buffer"),
                    ],
                    n_threads=1,
                )
            kernels[track_kernel_name] = xo.Kernel(
                c_name=track_kernel_name,
                args=[xo.Arg(xo.ThisClass, name='el'),
                    xo.Arg(Particles._XoStruct, name='particles'),
                    *plan_args,
                    xo.Arg(xo.Int64, name='flag_increment_at_element'),
                    xo.Arg(xo.Int8, pointer=True, name="io_buffer")]
            )

        # Generate per-particle kernels
        if '_per_particle_kernels' in data.keys():
            for nn, kk in data['_per_particle_kernels'].items():
                extra_c_source.append(
                    _generate_per_particle_kernel_source(
                        element_name=name, kernel_name=nn,
                        local_particle_function_name=kk.c_name,
                        additional_args=kk.args))
                if Particles._XoStruct not in depends_on:
                    depends_on.append(Particles._XoStruct)

                kernels.update(
                    {nn: xo.Kernel(
                        c_name=nn,
                        args=[
                        xo.Arg(xo.ThisClass, name='el'),
                        xo.Arg(Particles._XoStruct, name='particles'),
                        *kk.args,
                        xo.Arg(xo.Int64, name='flag_increment_at_element'),
                        xo.Arg(xo.Int8, pointer=True, name="io_buffer"),
                    ])}
                )

        # Call HybridClass metaclass
        data['_depends_on'] = depends_on
        data['_extra_c_sources'] = extra_c_source
        og_kernels = data.get('_kernels', {}).copy()
        data['_kernels'] = kernels
        new_class = xo.MetaHybridClass.__new__(cls, name, bases, data)

        # Attach some information to the class
        new_class._magnet_plan = magnet_plan
        new_class._track_kernel_name = track_kernel_name
        new_class._track_kernel_name_tpsa = track_kernel_name_tpsa
        new_class._prepare_plan_kernel_name = prepare_plan_kernel_name
        if '_internal_record_class' in data.keys():
            new_class._XoStruct._internal_record_class = data['_internal_record_class']
            new_class._internal_record_class = data['_internal_record_class']

        float_or_tpsa_accessors = _generate_float_or_tpsa_accessors(new_class._XoStruct)
        if float_or_tpsa_accessors is not None:
            new_class._XoStruct._extra_c_sources.insert(0, float_or_tpsa_accessors)

        for ff in new_class._XoStruct._fields:
            if ff.ftype is FloatOrTpsa:
                pyname = new_class._rename.get(ff.name, ff.name)
                setattr(new_class, pyname, _FieldOfBeamElement(
                    ff.name, ff, new_class.__dict__[pyname]))

        # Attach methods corresponding to per-particle kernels
        if '_per_particle_kernels' in data.keys():
            for nn, desc in data['_per_particle_kernels'].items():
                setattr(new_class, nn, PerParticlePyMethodDescriptor(
                    kernel_name=nn,
                    additional_arg_names=tuple(arg.name for arg in desc.args),
                ))

        # Attach methods corresponding to kernels
        for nn, desc in og_kernels.items():
            setattr(new_class, nn, PyMethodDescriptor(
                kernel_name=nn,
                additional_arg_names=tuple(arg.name for arg in desc.args),
            ))

        return new_class


class BeamElement(xo.HybridClass, metaclass=MetaBeamElement):

    iscollective = False
    behaves_like_drift = False
    allow_track = True
    has_backtrack = False
    allow_loss_refinement = False
    allow_rot_and_shift = True
    skip_in_loss_location_refinement = False
    needs_rng = False
    name_associated_aperture = None
    prototype = None

    def __init__(self, *args, **kwargs):
        xo.HybridClass.__init__(self, *args, **kwargs)
        if getattr(self, "_float_or_tpsa_fields", ()):
            self.__dict__.setdefault("_tpsa_handles", {})
            self.__dict__.setdefault("_tpsa_descriptor", None)

    def enable_tpsa(self, descriptor_or_proto, reuse_cached=False):
        """Enable independently owned, pointer-stable real TPSA fields.

        Each field has the descriptor's full allocation order so later
        assignments can represent any polynomial on it. Assigning a TPSA
        copies its coefficients; assigning a scalar clears the nonconstant
        terms. Use ``field.const_part`` to retain higher-order coefficients.

        With ``reuse_cached``, restore the allocations kept by
        ``disable_tpsa(keep_series=True)`` and refresh their constant parts.
        """
        if not isinstance(self._buffer.context, xo.ContextCpu):
            raise NotImplementedError(
                "TPSA-enabled beam elements are only supported on CPU contexts")
        if isinstance(descriptor_or_proto, Tpsa):
            descriptor = descriptor_or_proto.descriptor
        else:
            descriptor = descriptor_or_proto
        if not self._float_or_tpsa_fields:
            raise ValueError("Element has no TPSA-capable fields")
        if self._xobject._tpsa_enabled:
            if reuse_cached:
                raise ValueError("reuse_cached needs a TPSA-disabled element")
            if _get_tpsa_descriptor(self) is not descriptor:
                raise ValueError("Element already enabled with another descriptor")
            return

        cached = None
        if reuse_cached:
            cached_descriptor, cached = self.__dict__.get("_tpsa_cached_handles", (None, None))
            if cached is None:
                raise ValueError("No cached TPSA series to reuse")
            if cached_descriptor != descriptor:
                raise ValueError("Cached TPSA series belong to another descriptor")

        # Read all scalars before publishing pointers. Keep the entire set of
        # new allocations alive before setting the enabled flag.
        scalars = {name: getattr(self, name) for name in self._float_or_tpsa_fields}
        if cached is None:
            handles = {name: descriptor.constant(value) for name, value in scalars.items()}
        else:
            handles = cached
            for name, value in scalars.items():
                handles[name].const_part = value

        for name, value in handles.items():
            setattr(self._xobject, name, value)
        self.__dict__["_tpsa_descriptor"] = descriptor
        self.__dict__["_tpsa_handles"] = handles
        self.__dict__.pop("_tpsa_cached_handles", None)
        self._xobject._tpsa_enabled = 1
        _mark_tpsa_fields_changed(self)

    def disable_tpsa(self, keep_series=False):
        """Put the constant parts back as doubles.

        ``keep_series`` retains owned allocations for
        ``enable_tpsa(reuse_cached=True)``; otherwise they are released.
        """
        if not getattr(self._xobject, "_tpsa_enabled", 0):
            if not keep_series:
                self.__dict__.pop("_tpsa_cached_handles", None)
            return
        handles = {name: getattr(self, name) for name in self._float_or_tpsa_fields}
        for name, value in handles.items():
            setattr(self._xobject, name, float(value.const_part))
        self._xobject._tpsa_enabled = 0
        if keep_series:
            self.__dict__["_tpsa_cached_handles"] = (self.__dict__["_tpsa_descriptor"], handles)
        else:
            self.__dict__.pop("_tpsa_cached_handles", None)
        self.__dict__["_tpsa_handles"] = {}
        self.__dict__["_tpsa_descriptor"] = None
        _mark_tpsa_fields_changed(self)

    @property
    def isthick(self):
        return self._isthick

    @isthick.setter
    def isthick(self, value):
        if value != self._isthick:
            raise AttributeError("The property 'isthick' cannot be changed dynamically for "
                             f"elements of type {self.__class__.__name__}")

    def init_pipeline(self, pipeline_manager, name, partners_names=[]):
        self._pipeline_manager = pipeline_manager
        self.name = name
        self.partners_names = partners_names

    def compile_kernels(self, *args, **kwargs):
        if 'apply_to_source' not in kwargs.keys():
            kwargs['apply_to_source'] = []
        kwargs['apply_to_source'].append(_handle_per_particle_blocks)

        only_if_needed = kwargs.pop('only_if_needed', True)

        xo.HybridClass.compile_kernels(
            self,
            extra_classes=[Particles._XoStruct],
            extra_compile_args=(),
            only_if_needed=only_if_needed,
            *args,
            **kwargs,
        )

    def compile_tpsa_kernels(self, only_if_needed=True):
        from madng_tpsa.paths import core_library

        from xtrack.tpsa.particles import TpsaParticleData

        context = self._buffer.context
        kernel_name = self._track_kernel_name_tpsa
        if only_if_needed and kernel_name in context.kernels:
            return

        kernel = type(self)._tpsa_track_kernel_description()
        if context.allow_prebuilt_kernels and not xo.settings.force_kernel_compilation:
            try:
                from xsuite import PREBUILT_KERNELS_LOCATION, get_suitable_kernel
                from xsuite.kernel_definitions import BASE_CONFIG
            except ImportError:
                kernel_info = None
            else:
                kernel_info = get_suitable_kernel(
                    config={**BASE_CONFIG, "XTRACK_TPSA_TRACK": True},
                    tracker_element_classes=[self._XoStruct],
                    classes=(),
                    context=context,
                )
            if kernel_info:
                kernels = context.kernels_from_file(
                    module_name=kernel_info["module_name"],
                    containing_dir=PREBUILT_KERNELS_LOCATION,
                    kernel_descriptions={kernel_name: kernel},
                    preload_libraries=(core_library(),),
                )
                context.kernels.update(kernels)

        if only_if_needed and kernel_name in context.kernels:
            return

        kernels = context.build_kernels(
            sources=[],
            kernel_descriptions={kernel_name: kernel},
            extra_classes=[self.__class__._XoStruct, TpsaParticleData],
            extra_headers=[
                "#define XTRACK_TPSA_TRACK",
                "#define XTRACK_MULTIPOLE_NO_SYNRAD",
                "#define restrict __restrict",
            ],
            apply_to_source=[_handle_per_particle_blocks],
            extra_compile_args=("-include", "complex"),
            preload_libraries=(core_library(),),
            compiler_language="c++",
        )
        context.kernels.update(kernels)

    @classmethod
    def _tpsa_track_kernel_description(cls):
        from xtrack.tpsa.particles import TpsaParticleData

        kernel_name = cls._track_kernel_name_tpsa
        if kernel_name is None:
            return None
        return xo.Kernel(
            c_name=kernel_name,
            args=[
                xo.Arg(cls._XoStruct, name='el'),
                xo.Arg(TpsaParticleData, name='particles'),
                xo.Arg(xo.Int64, name='flag_increment_at_element'),
                xo.Arg(xo.Int8, pointer=True, name="io_buffer"),
            ],
        )

    def track(self, particles=None, increment_at_element=False):
        if not self.allow_track:
            raise RuntimeError(f"BeamElement {self.__class__.__name__} "
                             + f"has no valid track method.")
        elif particles is None:
            raise RuntimeError("Please provide particles to track!")

        if not isinstance(particles, xt.Particles):
            from xtrack.tpsa import ParticlesTpsa
            if not isinstance(particles, ParticlesTpsa):
                raise TypeError(f"Cannot track particles of type {type(particles)}")
            for owner in _tpsa_field_owners(self):
                _validate_tpsa_descriptor(owner, particles.descriptor)
            context = self._buffer.context
            if self._track_kernel_name_tpsa not in context.kernels:
                self.compile_tpsa_kernels()
            _track_kernel = context.kernels[self._track_kernel_name_tpsa]

            if hasattr(self, 'io_buffer') and self.io_buffer is not None:
                io_buffer_arr = self.io_buffer.buffer
            else:
                io_buffer_arr = context.zeros(1, dtype=np.int8)  # dummy

            _track_kernel.description.n_threads = 1
            _track_kernel(el=self._xobject, particles=particles._xobject,
                          flag_increment_at_element=increment_at_element,
                          io_buffer=io_buffer_arr)
            if particles._xobject.state <= 0:
                raise RuntimeError(
                    f"TPSA map lost while tracking {self.__class__.__name__}")
            return None

        if getattr(self, "_tpsa_enabled", 0):
            raise RuntimeError(
                "Cannot track normal Particles through a TPSA-enabled "
                f"{self.__class__.__name__}. Disable TPSA on the element first."
            )

        if self.needs_rng and not particles._has_valid_rng_state():
            particles._init_random_number_generator()

        context = self._buffer.context

        if self._track_kernel_name not in context.kernels:
            self.compile_kernels()

        _track_kernel = context.kernels[self._track_kernel_name]

        if hasattr(self, 'io_buffer') and self.io_buffer is not None:
            io_buffer_arr = self.io_buffer.buffer
        else:
            io_buffer_arr = context.zeros(1, dtype=np.int8)  # dummy

        plan_kwargs = {}
        if self._prepare_plan_kernel_name is not None:
            # A magnet: prepare its plan, then track the particles through it
            plan = getattr(self, '_track_magnet_plan', None)
            if plan is None or plan._context is not context:
                plan = MagnetPlan(_context=context)
                self._track_magnet_plan = plan
            context.kernels[self._prepare_plan_kernel_name](
                el=self._xobject, plan=plan, io_buffer=io_buffer_arr)
            plan_kwargs['magnet_plan'] = plan

        _track_kernel.description.n_threads = particles._capacity
        _track_kernel(el=self._xobject, particles=particles,
                      flag_increment_at_element=increment_at_element,
                      io_buffer=io_buffer_arr, **plan_kwargs)

    @property
    def context(self):
        return self._buffer.context

    def _arr2ctx(self, arr):
        ctx = self._buffer.context

        if isinstance(arr, list):
            arr = np.array(arr)

        if np.isscalar(arr):
            if hasattr(arr, 'item'):
                return arr.item()
            else:
                return arr
        elif isinstance(arr, ctx.nplike_array_type):
            return arr
        elif isinstance(arr, np.ndarray):
            return ctx.nparray_to_context_array(arr)
        else:
            raise ValueError("Invalid array type")

    def xoinitialize(self, **kwargs):
        rot_s_rad = kwargs.pop('rot_s_rad', kwargs.pop('_rot_s_rad', None))
        shift_x = kwargs.pop('shift_x', kwargs.pop('_shift_x', None))
        shift_y = kwargs.pop('shift_y', kwargs.pop('_shift_y', None))
        shift_s = kwargs.pop('shift_s', kwargs.pop('_shift_s', None))
        rot_x_rad = kwargs.pop('rot_x_rad', kwargs.pop('_rot_x_rad', None))
        rot_y_rad = kwargs.pop('rot_y_rad', kwargs.pop('_rot_y_rad', None))
        rot_s_rad_no_frame = kwargs.pop('rot_s_rad_no_frame', kwargs.pop('_rot_s_rad_no_frame', None))

        xo.HybridClass.xoinitialize(self, **kwargs)

        if rot_s_rad is not None:
            self.rot_s_rad = rot_s_rad

        rot_s_rad_legacy_from_trig = False
        sin_s_rad = 0
        cos_s_rad = 1

        if '_sin_rot_s' in kwargs or '_cos_rot_s' in kwargs:
            rot_s_rad_legacy_from_trig = True
            sin_s_rad = kwargs.pop('_sin_rot_s', 0)
            cos_s_rad = kwargs.pop('_cos_rot_s', 0)

        if rot_s_rad_legacy_from_trig:
            computed_rot_s_rad = np.arctan2(sin_s_rad, cos_s_rad)
            if rot_s_rad is not None:
                if not np.isclose(rot_s_rad, computed_rot_s_rad, atol=1e-14, rtol=1e-14):
                    raise ValueError(
                        f'{type(self).__name__} initialised with both `rot_s_rad` '
                        f'and `_sin_rot_s` or `_cos_rot_s` arguments, but they are '
                        f'inconsistent with each other.'
                    )
            else:
                self.rot_s_rad = computed_rot_s_rad

        if shift_x is not None:
            self.shift_x = shift_x

        if shift_y is not None:
            self.shift_y = shift_y

        if shift_s is not None:
            self.shift_s = shift_s

        if rot_x_rad is not None:
            self.rot_x_rad = rot_x_rad

        if rot_y_rad is not None:
            self.rot_y_rad = rot_y_rad

        if rot_s_rad_no_frame is not None:
            self.rot_s_rad_no_frame = rot_s_rad_no_frame

    def to_dict(self, **kwargs):
        if getattr(self._xobject, "_tpsa_enabled", 0):
            raise NotImplementedError(
                "Serializing TPSA-enabled beam elements is not supported. "
                "Call `disable_tpsa` to discard TPSA parameters in the elements."
            )
        dct = xo.HybridClass.to_dict(self, **kwargs)
        if self.name_associated_aperture is not None:
            dct['name_associated_aperture'] = self.name_associated_aperture
        if hasattr(self, 'extra') and self.extra:
            dct['extra'] = self.extra.copy()
        if hasattr(self, 'prototype') and self.prototype is not None:
            dct['prototype'] = self.prototype
        return dct

    @classmethod
    def from_dict(cls, dct, **kwargs):
        if 'name_associated_aperture' in dct.keys():
            name_associated_aperture = dct.pop('name_associated_aperture')
        else:
            name_associated_aperture = None

        instance = xo.HybridClass._static_from_dict(cls, dct, **kwargs)
        instance.name_associated_aperture = name_associated_aperture

        if 'extra' in dct.keys():
            instance.extra = dct['extra'].copy()
        if 'prototype' in dct.keys():
            instance.prototype = dct['prototype']
        return instance

    def copy(self, **kwargs):
        if getattr(self._xobject, "_tpsa_enabled", 0):
            raise NotImplementedError(
                "Copying TPSA-enabled beam elements is not supported")
        out = super().copy(**kwargs)
        if hasattr(self, 'extra'):
            try:
                out.extra = self.extra.copy()
            except AttributeError:
                out.extra = self.extra
        if hasattr(self, 'prototype'):
            out.prototype = self.prototype
        return out

    @property
    def transformations_active(self):
        if not self.allow_rot_and_shift:
            return False
        if hasattr(self, '_parent') and self.rot_and_shift_from_parent:
            return self._parent.transformations_active()
        if np.any([
            self.shift_x,
            self.shift_y,
            self.shift_s,
            self.rot_s_rad,
            self.rot_x_rad,
            self.rot_y_rad,
            self.rot_s_rad_no_frame,
        ]):
            return True
        return False

    @property
    def _add_to_repr(self):
        out = []
        if hasattr(self, 'parent_name'):
            out.append('parent_name')
        return out

class Replica:
    def __init__(self, parent_name):
        self.parent_name = parent_name

    def __repr__(self):
        return f'Replica(parent_name="{self.parent_name}")'

    def to_dict(self):
        return {
            '__class__': 'Replica',
            'parent_name': self.parent_name}

    @classmethod
    def from_dict(cls, dct, **kwargs):
        return cls(parent_name=dct['parent_name'])

    def copy(self, **kwargs):
        return Replica(parent_name=self.parent_name)

    def resolve(self, element_container, get_name=False):
        if hasattr(element_container, '_element_dict'):
            element_container = element_container._element_dict
        target_name = self.parent_name
        visited = {target_name}
        while isinstance(element := element_container[target_name], Replica):
            target_name = element.parent_name
            if target_name in visited:
                raise RecursionError(
                    f"Resolving replica of `{self.parent_name}` leads to a "
                    "circular reference: check the correctness of your line."
                )
            visited.add(target_name)

        if get_name:
            return target_name

        return element_container[target_name]

class PerParticlePyMethod:

    def __init__(self, kernel_name, element, additional_arg_names):
        self.kernel_name = kernel_name
        self.element = element
        self.additional_arg_names = additional_arg_names

    def __call__(self, particles, increment_at_element=False, **kwargs):
        instance = self.element
        context = instance._context

        only_if_needed = kwargs.pop('only_if_needed', True)
        BeamElement.compile_kernels(instance, only_if_needed=only_if_needed)
        kernel = context.kernels[self.kernel_name]

        if hasattr(self.element, 'io_buffer') and self.element.io_buffer is not None:
            io_buffer_arr = self.element.io_buffer.buffer
        else:
            io_buffer_arr = context.zeros(1, dtype=np.int8)  # dummy

        kernel.description.n_threads = particles._capacity
        kernel(el=self.element._xobject,
               particles=particles,
               flag_increment_at_element=increment_at_element,
               io_buffer=io_buffer_arr,
               **kwargs)


class PerParticlePyMethodDescriptor:
    def __init__(self, kernel_name, additional_arg_names):
        self.kernel_name = kernel_name
        self.additional_arg_names = additional_arg_names

    def __get__(self, instance, owner):
        return PerParticlePyMethod(kernel_name=self.kernel_name,
                                   element=instance,
                                   additional_arg_names=self.additional_arg_names)


class PyMethod:

    def __init__(self, kernel_name, element, additional_arg_names):
        self.kernel_name = kernel_name
        self.element = element
        self.additional_arg_names = additional_arg_names

    def __call__(self, **kwargs):
        instance = self.element
        context = instance._context

        only_if_needed = kwargs.pop('only_if_needed', True)
        BeamElement.compile_kernels(instance, only_if_needed=only_if_needed)
        kernel = context.kernels[self.kernel_name]

        el_var_name = None
        for arg in instance._kernels[self.kernel_name].args:
            if arg.atype == instance.__class__._XoStruct:
                el_var_name = arg.name
        if el_var_name is None:
            raise ValueError(f"Kernel {self.kernel_name} does not depend "
                           + f"on element type {instance.__class__._XoStruct} "
                           + f"which it is attached to!")
        kwargs[el_var_name] = instance._xobject

        return kernel(**kwargs)


class PyMethodDescriptor:
    def __init__(self, kernel_name, additional_arg_names):
        self.kernel_name = kernel_name
        self.additional_arg_names = additional_arg_names

    def __get__(self, instance, owner):
        return PyMethod(kernel_name=self.kernel_name,
                        element=instance,
                        additional_arg_names=self.additional_arg_names)
