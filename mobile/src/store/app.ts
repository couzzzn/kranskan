import { create } from 'zustand';
import type { RecognitionFrame } from '../camera/useRecognition';
import type { Classification } from '../ml/classifier';
import type { Language } from '../i18n';
import type { ModelContract } from '../ml/contract';
import type { DelegatePreference } from '../ml/models';
import { pipelineDefaults, type PipelineOptions } from '../ml/pipeline';

export interface Settings extends PipelineOptions {
  delegate: DelegatePreference;
  targetFps: number;
  debug: boolean;
  language: Language;
}

export interface HistoryItem {
  classId: number;
  label: string;
  score: number;
  seenAt: number;
  alternatives: Classification[];
}

export function defaultSettings(contract: ModelContract): Settings {
  return {
    ...pipelineDefaults(contract),
    delegate: 'gpu',
    targetFps: 15,
    debug: false,
    language: 'system',
  };
}

interface State {
  settings: Settings | null;
  history: HistoryItem[];
  recent: HistoryItem[];
  paused: boolean;
  setPaused(paused: boolean): void;
  initialize(settings: Settings): void;
  setSettings(update: Partial<Settings>): void;
  record(frame: RecognitionFrame): void;
  clearHistory(): void;
}

const dedupMs = 5_000;
const historyLimit = 200;

export const useStore = create<State>((set) => ({
  settings: null,
  history: [],
  recent: [],
  paused: false,
  setPaused: (paused) => set({ paused }),
  initialize: (settings) => set({ settings }),
  setSettings: (update) =>
    set((state) => (state.settings ? { settings: { ...state.settings, ...update } } : state)),
  clearHistory: () => set({ history: [] }),
  record: ({ signs, capturedAt }) => {
    set((state) => {
      const recent = new Map(
        state.recent
          .filter((item) => capturedAt - item.seenAt < dedupMs)
          .map((item) => [item.classId, item]),
      );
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
        recent.set(item.classId, item);
        const previous = history.find((entry) => entry.classId === item.classId);
        if (!previous || capturedAt - previous.seenAt >= dedupMs) {
          history = [item, ...history].slice(0, historyLimit);
        }
      }
      return {
        recent: [...recent.values()].sort((a, b) => b.seenAt - a.seenAt).slice(0, 12),
        history,
      };
    });
  },
}));

export function useSettings(): Settings {
  const settings = useStore((state) => state.settings);
  if (!settings) throw new Error('Recognition settings have not been initialized.');
  return settings;
}
