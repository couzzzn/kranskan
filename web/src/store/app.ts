import { create } from 'zustand';
import type { Language } from '../i18n';
import type { ModelContract } from '../ml/contract';
import type { Provider } from '../ml/models';
import { pipelineDefaults, type PipelineOptions } from '../ml/pipeline';

export interface Settings extends PipelineOptions {
  provider: Provider;
  cycleSeconds: number;
  debug: boolean;
  speech: boolean;
  language: Language;
}

export function isIOS(platform = globalThis.navigator): boolean {
  return Boolean(
    platform &&
    (/iPad|iPhone|iPod/.test(platform.userAgent) ||
      (platform.platform === 'MacIntel' && platform.maxTouchPoints > 1)),
  );
}

export function defaultSettings(contract: ModelContract): Settings {
  return {
    ...pipelineDefaults(contract),
    provider: isIOS() ? 'wasm' : 'webgpu',
    targetFps: isIOS() ? 5 : 12,
    cycleSeconds: 5,
    debug: false,
    speech: false,
    language: 'system',
  };
}

interface State {
  settings: Settings | null;
  initialize(settings: Settings): void;
  setSettings(update: Partial<Settings>): void;
}

export const useStore = create<State>((set) => ({
  settings: null,
  initialize: (settings) => set({ settings }),
  setSettings: (update) =>
    set((state) => (state.settings ? { settings: { ...state.settings, ...update } } : state)),
}));
