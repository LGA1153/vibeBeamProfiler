"""Display and analysis preferences. No SDK settings or measurement data."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path

from .application_state import COLORMAPS, OVERLAY_MODES, AnalysisProfile, BeamMarkers, DisplayOptions
from .measurement_statistics import MAX_AVERAGE_WINDOW_SIZE, MIN_AVERAGE_WINDOW_SIZE
from .preferences import write_settings


def _flag(data, key, default):
    value = data.get(key)
    return value if isinstance(value, bool) else default


def _integer(data, key, low, high, default):
    value = data.get(key)
    return value if type(value) is int and low <= value <= high else default


def _profile(data: dict) -> AnalysisProfile:
    return AnalysisProfile(
        adaptive=_flag(data, 'adaptive', AnalysisProfile.adaptive),
        max_width=_integer(data, 'max_width', 128, 2048, AnalysisProfile.max_width),
        average=_flag(data, 'average', AnalysisProfile.average),
        window_size=_integer(data, 'window_size', MIN_AVERAGE_WINDOW_SIZE,
                             MAX_AVERAGE_WINDOW_SIZE, AnalysisProfile.window_size),
    )


@dataclass(frozen=True)
class DisplayPreferences:
    display: DisplayOptions = field(default_factory=DisplayOptions)
    gaussian: bool = False
    profiles: dict[str, AnalysisProfile] = field(default_factory=dict)
    units: dict[str, str] = field(default_factory=dict)

    @classmethod
    def read(cls, path: Path) -> DisplayPreferences:
        try:
            data = json.loads(path.read_text(encoding='utf-8-sig'))
        except FileNotFoundError:
            return cls()
        if not isinstance(data, dict):
            raise ValueError(f'Invalid settings in {path.name}')
        display = DisplayOptions(
            markers=BeamMarkers.from_mapping(data),
            delta_font=_integer(data, 'delta_font', 12, 200, DisplayOptions.delta_font),
            d4sigma=_flag(data, 'd4sigma', DisplayOptions.d4sigma),
            fwhm=_flag(data, 'fwhm', DisplayOptions.fwhm),
        )
        if data.get('cmap') in COLORMAPS:
            display.cmap = data['cmap']
        if isinstance(data.get('overlay_mode'), str) and data['overlay_mode'] in OVERLAY_MODES:
            display.overlay_mode = data['overlay_mode']
        gaussian = _flag(data, 'gaussian', False)
        if not display.enabled_metrics(gaussian):
            display.d4sigma = True
        enabled = display.enabled_metrics(gaussian)
        display.metric = data['metric'] if data.get('metric') in enabled else enabled[0]
        profiles, units = data.get('profiles'), data.get('units')
        return cls(display, gaussian,
                   {k: _profile(v) for k, v in profiles.items() if isinstance(v, dict)}
                   if isinstance(profiles, dict) else {},
                   {k: v for k, v in units.items() if v in ('px', 'um', 'mm')}
                   if isinstance(units, dict) else {})

    def write(self, path: Path) -> None:
        # Keep the original four marker keys at the top level for older files.
        data = asdict(self.display)
        data.update(data.pop('markers'))
        data.update(gaussian=self.gaussian, units=self.units,
                    profiles={key: asdict(value) for key, value in self.profiles.items()})
        write_settings(path, data)
