"""NiceGUI page lifetime. Only the current owner builds a profiler view."""

from __future__ import annotations

from nicegui import Client, context, ui

from .application import ProfilerApplication
from .control import Lease
from .web_widgets import workspace_styles


class ProfilerSite:
    def __init__(self, application: ProfilerApplication):
        self.application = application
        self.main: BrowserPage | None = None

    def index(self) -> None:
        BrowserPage(self, context.client)


class BrowserPage:
    """The site holds only the connected main page. Other pages have no live timers."""

    def __init__(self, site: ProfilerSite, client: Client):
        self.site = site
        self.client = client
        self.control = site.application.cameras.control
        self.lease: Lease | None = None
        self._connections = 0
        workspace_styles()
        self.header = ui.header(elevated=True).classes('text-white').style('background: #205782')
        self.header.set_visibility(False)
        self.content = ui.column().classes('w-full gap-2')
        self.view = None
        client.on_connect(self.enter)
        client.on_disconnect(self.leave)
        client.on_delete(self.detach)

    def enter(self) -> None:
        self._connections += 1
        lease = self.control.enter(self.client.id)
        if lease is None:
            self.show_prompt()
        elif lease is not self.lease:
            self.show_main(lease)

    def leave(self) -> None:
        # A replacement socket may have completed its handshake before the
        # previous socket's disconnect event reaches this NiceGUI client.
        self._connections = max(0, self._connections - 1)
        if not self._connections:
            self.detach()

    def detach(self) -> None:
        self._connections = 0
        self.control.release(self.lease)
        if self.site.main is self:
            self.site.main = None
        if self.view:
            self.view.stop_rendering()
        self.lease = None
        self.view = None

    def take_over(self) -> None:
        if not self._connections or self.lease is not None:
            return
        previous = self.site.main
        lease = self.control.take_over(self.client.id)
        if previous:
            previous.show_prompt()
        self.show_main(lease)

    def show_prompt(self) -> None:
        if self.view:
            self.view.stop_rendering()
        self.lease = None
        self.view = None
        with self.client:
            self.header.clear()
            self.header.set_visibility(False)
            self.content.clear()
            with self.content, ui.card().classes('mx-auto mt-24 gap-4 p-6'):
                ui.label('Laser Beam Profiler is in use').classes('text-h5')
                ui.label('Another page has control. Taking over keeps acquisition and measurements running.')
                ui.button('Take over', icon='swap_horiz', on_click=self.take_over)

    def show_main(self, lease: Lease) -> None:
        from .profiler_view import MainView

        self.site.main = self
        self.lease = lease
        with self.client:
            self.header.clear()
            self.header.set_visibility(True)
            self.content.clear()
            self.view = MainView(self.site.application, lease, self.header, self.content)
