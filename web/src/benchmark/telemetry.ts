export interface DeviceTelemetry {
  memoryBytes: number | null;
  memoryKind: 'jsHeap' | null;
  batteryLevel: number | null;
  batteryTemperatureC: null;
  thermalState: null;
}

export async function readTelemetry(): Promise<DeviceTelemetry> {
  const used = (performance as Performance & { memory?: { usedJSHeapSize: number } }).memory
    ?.usedJSHeapSize;
  const battery = (navigator as Navigator & { getBattery?: () => Promise<{ level: number }> })
    .getBattery;
  let batteryLevel: number | null = null;
  if (battery) {
    try {
      batteryLevel = (await battery.call(navigator)).level;
    } catch {
      // Battery access is optional and may be denied by the browser.
    }
  }
  return {
    memoryBytes: used ?? null,
    memoryKind: used === undefined ? null : 'jsHeap',
    batteryLevel,
    batteryTemperatureC: null,
    thermalState: null,
  };
}
