import asyncio
import time
from bleak import BleakClient, BleakScanner

from sensors import (
    DEVICE_NAMES, LOG_FILE, stats, create_stats, on_data,
    open_log, close_log, print_metrics,
)

RX_UUID = "6e400002-b5a3-f393-e0a9-e50e24dcca9e"
TX_UUID = "6e400003-b5a3-f393-e0a9-e50e24dcca9e"
SCAN_TIMEOUT = 15
CONNECT_TIMEOUT = 20
METRICS_INTERVAL = 5

clients = {}


async def connect_device(name, device):
    client = BleakClient(device, timeout=CONNECT_TIMEOUT)
    try:
        await client.connect()
        await client.start_notify(
            TX_UUID, lambda sender, data, name=name: on_data(name, data)
        )
        clients[name] = client
        stats[name]["connected"] = True
        print(f"Connected: {name}")
    except Exception as exc:
        print(f"Connection failed ({name}): {exc}")
        if client.is_connected:
            await client.disconnect()


async def start_device(name, client):
    stats[name] = create_stats()
    stats[name].update(connected=True, recording=True, start_time=time.monotonic())
    try:
        await client.write_gatt_char(RX_UUID, b"r", response=True)
        print(f"Recording started: {name}")
    except Exception as exc:
        stats[name]["recording"] = False
        print(f"Recording failed ({name}): {exc}")


async def stop_device(name, client):
    stats[name]["recording"] = False
    try:
        if client.is_connected:
            try:
                await client.write_gatt_char(RX_UUID, b"s", response=True)
            except Exception as exc:
                print(f"Stop command failed ({name}): {exc}")
            try:
                await client.stop_notify(TX_UUID)
            except Exception:
                pass
            await client.disconnect()
        print(f"Disconnected: {name}")
    except Exception as exc:
        print(f"Disconnect error ({name}): {exc}")
    finally:
        stats[name]["connected"] = False


async def metrics_loop(stop_event):
    while not stop_event.is_set():
        await asyncio.sleep(METRICS_INTERVAL)
        if not stop_event.is_set():
            print_metrics()


async def ble_main(stop_event):
    print("Scanning for Climbtrics wearables...")
    found = {}

    def on_discovered(device, advertisement):
        name = advertisement.local_name or device.name
        if name in DEVICE_NAMES:
            found[name] = device

    async with BleakScanner(detection_callback=on_discovered):
        # Check stop_event during scan so pressing q can stop promptly.
        for _ in range(SCAN_TIMEOUT * 10):
            if stop_event.is_set():
                return
            await asyncio.sleep(0.1)

    print(f"Found {len(found)} wearable(s): {', '.join(found) or 'none'}")
    if not found or stop_event.is_set():
        return

    await asyncio.gather(*(connect_device(name, device) for name, device in found.items()))
    if not clients:
        print("No successful connections.")
        return

    metrics_task = None
    try:
        if not stop_event.is_set():
            await asyncio.gather(*(start_device(name, client) for name, client in clients.items()))
            print(f"Logging to: {LOG_FILE}")
            metrics_task = asyncio.create_task(metrics_loop(stop_event))

        while not stop_event.is_set():
            connected = 0
            for name, client in clients.items():
                stats[name]["connected"] = client.is_connected
                if client.is_connected:
                    connected += 1
                else:
                    stats[name]["recording"] = False
            if connected == 0:
                print("All wearables disconnected.")
                break
            await asyncio.sleep(0.5)
    finally:
        if metrics_task is not None:
            metrics_task.cancel()
            await asyncio.gather(metrics_task, return_exceptions=True)
        await asyncio.gather(
            *(stop_device(name, client) for name, client in clients.items()),
            return_exceptions=True,
        )
        clients.clear()
        print_metrics()


def run_ble(stop_event):
    try:
        open_log()
        asyncio.run(ble_main(stop_event))
    except Exception as exc:
        print(f"BLE receiver error: {exc}")
    finally:
        close_log()
        print(f"BLE data saved to {LOG_FILE}")