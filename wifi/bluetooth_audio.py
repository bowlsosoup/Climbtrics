"""Discover Classic Bluetooth audio devices and route Pi playback to them."""

import asyncio
import json
import re
import threading

BLUEZ = "org.bluez"
ADAPTER = "org.bluez.Adapter1"
DEVICE = "org.bluez.Device1"
A2DP_SINK = "0000110b-0000-1000-8000-00805f9b34fb"
AGENT_PATH = "/org/climbtrics/audio_agent"


def audio_devices(objects):
    devices = {}
    for path, interfaces in objects.items():
        props = {key: value.value for key, value in interfaces.get(DEVICE, {}).items()}
        address = props.get("Address")
        if not address or props.get("AddressType") == "random":
            continue
        name = props.get("Alias") or props.get("Name") or address
        if any(str(props.get(key, "")).lower().startswith("climbtrics-")
               for key in ("Alias", "Name")):
            continue
        # Unpaired headphones can advertise their Classic class before SDP lists A2DP.
        device_class = props.get("Class", 0)
        audio_class = (device_class & 0x1F00) == 0x0400 and (
            (device_class & 0xFC) in (4, 8, 16, 20, 24, 28, 32))
        has_a2dp = A2DP_SINK in [uuid.lower() for uuid in props.get("UUIDs", [])]
        if not (has_a2dp or audio_class):
            continue
        device = {"address": address, "name": name, "paired": props.get("Paired", False),
                  "connected": props.get("Connected", False)}
        previous = devices.get(address)
        if previous is None or (device["connected"], device["paired"]) > (
                previous[1]["connected"], previous[1]["paired"]):
            devices[address] = (path, device)
    return devices


async def pulse(*args):
    try:
        process = await asyncio.create_subprocess_exec(
            "pactl", *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    except FileNotFoundError as exc:
        raise ValueError("Install pactl (pulseaudio-utils) to route the Pi's audio.") from exc
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(), 3)
    except (TimeoutError, asyncio.CancelledError):
        if process.returncode is None:
            process.kill()
        await process.wait()
        raise
    if process.returncode:
        raise ValueError(stderr.decode(errors="replace").strip() or "Could not access the Pi's audio service.")
    return stdout.decode()


async def select_output(address):
    prefix = address.replace(":", "_").lower()
    for _ in range(10):
        sinks = json.loads(await pulse("--format=json", "list", "sinks"))
        for sink in sinks:
            name = sink["name"]
            props = sink.get("properties", {})
            if not name.lower().startswith((f"bluez_output.{prefix}", f"bluez_sink.{prefix}")):
                continue
            profile = props.get("api.bluez5.profile") or props.get("bluetooth.protocol") or ""
            if profile and "a2dp" not in profile.lower():
                continue
            await pulse("set-default-sink", name)
            return
        await asyncio.sleep(.4)
    raise ValueError("Bluetooth connected, but the Pi has no A2DP audio output for this device.")


async def pair(bus, device, path):
    from dbus_fast import DBusError
    from dbus_fast.service import ServiceInterface, method

    class AudioAgent(ServiceInterface):
        def __init__(self):
            super().__init__("org.bluez.Agent1")

        def authorize(self, target):
            if target != path:
                raise DBusError("org.bluez.Error.Rejected", "Select the audio device in the dashboard.")

        @method()
        def RequestConfirmation(self, target: "o", passkey: "u"):
            self.authorize(target)

        @method()
        def RequestAuthorization(self, target: "o"):
            self.authorize(target)

        @method()
        def Cancel(self):
            pass

        @method()
        def Release(self):
            pass

    bus.export(AGENT_PATH, AudioAgent())
    manager = await interface(bus, "/org/bluez", "org.bluez.AgentManager1")
    await manager.call_register_agent(AGENT_PATH, "NoInputNoOutput")
    try:
        await asyncio.wait_for(device.call_pair(), 30)
    except TimeoutError as exc:
        try:
            await device.call_cancel_pairing()
        except DBusError:
            pass
        raise ValueError("Pairing timed out. Put the headphones in pairing mode and try again.") from exc


async def interface(bus, path, name):
    introspection = await bus.introspect(BLUEZ, path)
    return bus.get_proxy_object(BLUEZ, path, introspection).get_interface(name)


async def operate(action, address):
    from dbus_fast import BusType, DBusError, Variant
    from dbus_fast.aio import MessageBus

    bus = await MessageBus(bus_type=BusType.SYSTEM).connect()
    try:
        manager = await interface(bus, "/", "org.freedesktop.DBus.ObjectManager")
        objects = await manager.call_get_managed_objects()
        if action == "scan":
            powered = [path for path, props in objects.items()
                       if (powered_property := props.get(ADAPTER, {}).get("Powered"))
                       and powered_property.value]
            if not powered:
                raise ValueError("Turn on Bluetooth on the Pi before scanning.")
            adapter = await interface(bus, sorted(powered)[0], ADAPTER)
            await adapter.call_set_discovery_filter({"Transport": Variant("s", "bredr")})
            await adapter.call_start_discovery()
            try:
                await asyncio.sleep(9)
            finally:
                await adapter.call_stop_discovery()
        elif action in ("connect", "disconnect"):
            entry = audio_devices(objects).get(address)
            if entry is None:
                raise ValueError("Select a discovered Bluetooth audio device.")
            path, state = entry
            device = await interface(bus, path, DEVICE)
            if action == "disconnect":
                if state["connected"]:
                    await device.call_disconnect()
            else:
                if not state["paired"]:
                    await pair(bus, device, path)
                try:
                    await device.call_connect_profile(A2DP_SINK)
                except DBusError as exc:
                    if exc.type != "org.bluez.Error.AlreadyConnected":
                        raise
                await select_output(address)
        if action:
            objects = await manager.call_get_managed_objects()
        devices = sorted((device for _, device in audio_devices(objects).values()),
                         key=lambda device: (not device["connected"], not device["paired"], device["name"].casefold()))
        return {"devices": devices}
    finally:
        bus.disconnect()


class BluetoothAudio:
    def __init__(self):
        self.lock = threading.Lock()

    def request(self, action=None, address=""):
        if action not in (None, "scan", "connect", "disconnect"):
            raise ValueError("Invalid Bluetooth audio action.")
        if action in ("connect", "disconnect"):
            if not isinstance(address, str) or not re.fullmatch(r"(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}", address):
                raise ValueError("Select a Bluetooth audio device.")
            address = address.upper()
        if action and not self.lock.acquire(blocking=False):
            raise ValueError("Another Bluetooth audio request is in progress.")
        try:
            return asyncio.run(asyncio.wait_for(operate(action, address), 45 if action else 5))
        except ImportError as exc:
            raise ValueError("Install the project's Bluetooth dependencies on the Pi.") from exc
        except TimeoutError as exc:
            raise ValueError("The Pi's Bluetooth audio service did not respond in time.") from exc
        except Exception as exc:
            if isinstance(exc, ValueError):
                raise
            raise ValueError(f"Bluetooth audio: {exc}") from exc
        finally:
            if action:
                self.lock.release()
