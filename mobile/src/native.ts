import { requireNativeModule } from 'expo-modules-core';

export interface DeviceTelemetry {
  memoryBytes: number | null;
  memoryKind: 'pss' | 'physicalFootprint' | null;
  batteryLevel: number | null;
  batteryTemperatureC: number | null;
  thermalState: string | null;
}

export const deviceModule = requireNativeModule<{
  readAsset(name: string): Promise<string>;
  modelUri(name: string, contractVersion: number): Promise<string>;
  sample(): Promise<DeviceTelemetry>;
}>('KranskanTelemetry');
