import unittest

import numpy as np
from nicegui import ui
from nicegui.client import Client
from nicegui.page import page

from beam_profiler._camera_base import FrameSnapshot
from beam_profiler.analysis_service import AnalysisSettings, analyze_snapshot
from live_profiler_web import _update_histogram


class TestRawHistogram(unittest.TestCase):
    def test_black_frame_replaces_previous_counts_and_peak(self):
        client = Client(page('/histogram-test'), request=None)
        self.addCleanup(client.delete)
        with client:
            plot = ui.pyplot(close=False, figsize=(6, 1.35))
            for sequence, peak in enumerate((150, 0), start=1):
                frame = np.full((8, 8), peak, dtype=np.float32)
                snapshot = FrameSnapshot(frame, {}, 1, sequence, 0.0)
                result = analyze_snapshot(snapshot, AnalysisSettings(max_width=4))
                _update_histogram(result, plot)
                axis, = plot.fig.axes
                self.assertEqual(list(axis.lines[0].get_xdata()), [peak, peak])
                self.assertEqual(sum(bar.get_height() for bar in axis.patches), frame.size)
                self.assertEqual(axis.patches[0].get_height(), frame.size if peak == 0 else 0)


if __name__ == '__main__':
    unittest.main()
