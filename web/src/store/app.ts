import { create } from 'zustand';
import type { RecognitionFrame } from '../camera/useWebRecognition';
import type { Classification } from '../ml/classifier';
import type { Language } from '../i18n';
import type { ModelContract } from '../ml/contract';
import type { Provider } from '../ml/models';
import { pipelineDefaults, type PipelineOptions } from '../ml/pipeline';

export interface Settings extends PipelineOptions {
  provider: Provider;
  targetFps: number;
  debug: boolean;
  speech: boolean;
  language: Language;
}

export interface HistoryItem {
  classId: number;
  label: string;
  score: number;
  seenAt: number;
  alternatives: Classification[];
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
    debug: false,
    speech: false,
    language: 'system',
  };
}

interface State {
  settings: Settings | null;
  history: HistoryItem[];
  initialize(settings: Settings): void;
  setSettings(update: Partial<Settings>): void;
  record(frame: RecognitionFrame): HistoryItem[];
  clearHistory(): void;
}

const dedupMs = 5_000;
const historyLimit = 200;

export const useStore = create<State>((set) => ({
  settings: null,
  history: [],
  initialize: (settings) => set({ settings }),
  setSettings: (update) =>
    set((state) => (state.settings ? { settings: { ...state.settings, ...update } } : state)),
  clearHistory: () => set({ history: [] }),
  record: ({ signs, capturedAt }) => {
    const added: HistoryItem[] = [];
    set((state) => {
      let history = state.history;
      for (const sign of signs) {
        const best = sign.classes[0];
        if (!best) continue;
        const item = {
          classId: best.classId,
          label: best.label,
          score: best.score,
          seenAt: capturedAt,
          alternatives: sign.classes.slice(1),
        };
        const previous = history.find((entry) => entry.classId === item.classId);
        if (!previous || capturedAt - previous.seenAt >= dedupMs) {
          history = [item, ...history].slice(0, historyLimit);
          added.push(item);
        }
      }
      return history === state.history ? state : { history };
    });
    return added;
  },
}));
