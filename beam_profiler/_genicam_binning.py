"""Square hardware binning shared by MVS and GenTL."""

from ._camera_base import BaseCamera, CameraError


_AXES = ('BinningHorizontal', 'BinningVertical')


def integer_factors(low: int, high: int, step: int) -> dict[int, int]:
    # Some producers return the integer type limits for an unspecified range.
    if low < 1 or step < 1 or high - low > 256 * step:
        return {}
    return {n: n for n in range(low, high + 1, step)}


class GenICamCamera(BaseCamera):
    """Read factors as numbers, but write the actual driver codes or symbols."""

    def _binning_axis(self, name):
        """Return the factor-to-value mapping and setter for a writable node."""
        raise NotImplementedError

    def _sampling_factor(self, name: str) -> int:
        raise NotImplementedError

    def get_binning(self):
        return tuple(self._sampling_factor(name) for name in _AXES)

    def get_decimation(self):
        return self._sampling_factor('DecimationHorizontal'), self._sampling_factor('DecimationVertical')

    def get_supported_binning(self):
        horizontal, vertical = (self._binning_axis(name)[0] for name in _AXES)
        return tuple(sorted(horizontal.keys() & vertical.keys()))

    def _write_binning(self, factors):
        for name, factor in zip(_AXES, factors):
            # Writing Horizontal can also set Vertical and change its limits.
            if self._sampling_factor(name) == factor:
                continue
            values, write = self._binning_axis(name)
            if factor not in values or not write(name, values[factor]):
                raise CameraError(f"Camera rejected {name}={factor}")
            if self._sampling_factor(name) != factor:
                raise CameraError(f"{name} readback mismatch, expected {factor}")
