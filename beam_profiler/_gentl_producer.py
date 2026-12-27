"""One GenTL producer. Also runs as an isolated, passive discovery helper."""

import json
from pathlib import Path
import sys

from genicam import gentl as tl


def optional(module, key, default=''):
    try:
        return getattr(module, key)
    except (tl.NotImplementedException, tl.NotAvailableException, tl.NoDataException, tl.InvalidIdException):
        return default


class Producer:
    """Keep existing interfaces alive when refreshing a connected camera."""

    def __init__(self, path: Path):
        if path.suffix.lower() != '.cti' or not path.is_file():
            raise FileNotFoundError(f'GenTL producer not found: {path}')
        self.producer = tl.GenTLProducer.create_producer()
        self.system = None
        self.interfaces = {}
        try:
            self.producer.open(str(path))
            self.system = self.producer.create_system()
            self.system.open()
        except Exception:
            self.close()
            raise

    def close(self):
        for interface in self.interfaces.values():
            if interface.is_open():
                interface.close()
        if self.system and self.system.is_open():
            self.system.close()
        if self.producer.is_open():
            self.producer.close()

    def records(self):
        """Yield only TL descriptors. Never create or open a camera here."""
        self.system.update_interface_info_list(500)
        for entry in self.system.interface_info_list:
            key = entry.id_
            if key not in self.interfaces:
                interface = entry.create_interface()
                interface.open()
                self.interfaces[key] = interface
            interface = self.interfaces[key]
            interface.update_device_info_list(500)
            for device in interface.device_info_list:
                yield dict(transport_name=f'GenTL {device.tl_type}', model=device.model,
                           serial=optional(device, 'serial_number'), manufacturer=device.vendor,
                           user_id=optional(device, 'user_defined_name'),
                           device_version=optional(device, 'version'),
                           camera_name=f'{key}/{device.id_}'), device


if __name__ == '__main__':
    # Some native libraries print diagnostics on either output stream. Mark
    # the response and publish it only after successful native cleanup.
    producer = Producer(Path(sys.argv[1]))
    try:
        records = [record for record, _ in producer.records()]
    finally:
        producer.close()
    print('\nGENTL_DEVICES=' + json.dumps(records, ensure_ascii=True))
