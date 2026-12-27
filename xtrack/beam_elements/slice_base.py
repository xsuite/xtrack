import xobjects as xo

from ..base_element import BeamElement
from ..random import RandomUniformAccurate, RandomExponential

ID_RADIATION_FROM_PARENT = 10

COMMON_SLICE_XO_FIELDS = {
    'radiation_flag': xo.Field(xo.Int64, default=ID_RADIATION_FROM_PARENT),
    'delta_taper': xo.Float64,
    'weight': xo.Float64,
    # Fraction of the parent's length, so that it follows changes of the length.
    # The offset in metres is given by the `slice_offset` property (Python) and
    # by the generated `get_slice_offset` accessor (C).
    '_slice_offset_fraction': xo.Float64,
}


class _ThinSliceHasKnlKsl:
    @property
    def hxl(self):
        return getattr(self._parent, 'hxl', 0) * self.weight

    def has_active_kick(self):
        return bool(self.weight and self._parent.has_active_kick())

    def get_total_knl_ksl(self):
        knl, ksl = self._parent.get_total_knl_ksl()
        return self.weight * knl, self.weight * ksl


class _SliceBase:
    allow_rot_and_shift = False
    _skip_in_to_dict = ['_parent']
    has_backtrack = True
    _force_moveable = True

    _depends_on = [RandomUniformAccurate, RandomExponential]

    # Offset in metres waiting for the parent to be attached. Used only for
    # slices saved before the offset was stored as a fraction.
    _pending_slice_offset = None

    def __init__(self, slice_offset=None, **kwargs):
        super().__init__(**kwargs)
        if slice_offset is not None:
            self.slice_offset = slice_offset

    @property
    def slice_offset(self):
        """Distance in metres from the parent's entrance to the slice."""
        if self._pending_slice_offset is not None:
            return self._pending_slice_offset
        if self._slice_offset_fraction == 0:
            return 0.
        if self._parent is None:
            raise RuntimeError(
                'The slice offset is known only after the slice is attached to '
                'its parent. Please build the tracker of the line first.')
        return self._slice_offset_fraction * self._parent.length

    @slice_offset.setter
    def slice_offset(self, value):
        self._pending_slice_offset = value
        if self._parent is not None:
            self._resolve_pending_slice_offset(self._parent)

    def _resolve_pending_slice_offset(self, parent):
        if self._pending_slice_offset is None:
            return
        offset = self._pending_slice_offset
        self._slice_offset_fraction = offset / parent.length if offset else 0.
        self._pending_slice_offset = None

    def to_dict(self, **kwargs):
        dct = BeamElement.to_dict(self, **kwargs)
        dct['parent_name'] = self.parent_name
        if self._pending_slice_offset is not None:
            dct['slice_offset'] = self._pending_slice_offset
        return dct

    @classmethod
    def from_dict(cls, dct, **kwargs):
        obj = super().from_dict(dct, **kwargs)
        obj.parent_name = dct['parent_name']
        return obj

    def copy(self, **kwargs):
        out = BeamElement.copy(self, **kwargs)
        out._parent = None
        out.parent_name = self.parent_name
        return out
