import { useLocale } from '../i18n';
import type { ModelAssets } from '../ml/models';
import { defaultSettings, useStore, type Settings as Preferences } from '../store/app';

type NumberField =
  'detectionThreshold' | 'classificationThreshold' | 'nmsIou' | 'maxCrops' | 'topK' | 'targetFps';

function NumberControl({
  name,
  label,
  value,
  max,
  min,
  step,
  suffix,
}: {
  name: NumberField;
  label: string;
  value: number;
  max: number;
  min: number;
  step: number;
  suffix?: string;
}) {
  const change = useStore((state) => state.setSettings);
  return (
    <div className="setting-row">
      <label htmlFor={name}>{label}</label>
      <div className="range">
        <input
          type="range"
          id={name}
          min={min}
          max={max}
          step={step}
          value={value}
          onChange={(event) => change({ [name]: Number(event.target.value) })}
        />
        <output htmlFor={name}>
          {suffix === '%' ? Math.round(value * 100) : value}
          {suffix}
        </output>
      </div>
    </div>
  );
}

export function Settings({
  assets,
  settings,
  setSpeech,
}: {
  assets: ModelAssets;
  settings: Preferences;
  setSpeech: (enabled: boolean) => void;
}) {
  const { t } = useLocale();
  const change = useStore((state) => state.setSettings);
  return (
    <div className="settings">
      <section className="panel">
        <div className="panel-heading">
          <h2>{t.recognition}</h2>
        </div>
        <div className="setting-body">
          <div className="setting-row">
            <label htmlFor="variant">{t.classifier}</label>
            <select
              id="variant"
              value={settings.variant}
              onChange={(event) =>
                change({ variant: event.target.value === 'int8' ? 'int8' : 'float' })
              }
            >
              <option value="float">Float32</option>
              <option value="int8">INT8</option>
            </select>
          </div>
          <NumberControl
            name="detectionThreshold"
            label={t.detectionThreshold}
            value={settings.detectionThreshold}
            min={0}
            max={1}
            step={0.01}
            suffix="%"
          />
          <NumberControl
            name="classificationThreshold"
            label={t.classificationThreshold}
            value={settings.classificationThreshold}
            min={0}
            max={1}
            step={0.01}
            suffix="%"
          />
          <NumberControl
            name="nmsIou"
            label={t.nms}
            value={settings.nmsIou}
            min={0}
            max={1}
            step={0.01}
            suffix="%"
          />
          <NumberControl
            name="maxCrops"
            label={t.maxCrops}
            value={settings.maxCrops}
            min={1}
            max={Math.max(settings.maxCrops, assets.contract.classifier.max_crops, 10)}
            step={1}
          />
          <NumberControl
            name="topK"
            label={t.topK}
            value={settings.topK}
            min={1}
            max={assets.labels.length}
            step={1}
          />
        </div>
      </section>
      <section className="panel">
        <div className="panel-heading">
          <h2>{t.performance}</h2>
        </div>
        <div className="setting-body">
          <div className="setting-row">
            <label htmlFor="provider">{t.provider}</label>
            <select
              id="provider"
              value={settings.provider}
              onChange={(event) =>
                change({ provider: event.target.value === 'wasm' ? 'wasm' : 'webgpu' })
              }
            >
              <option value="webgpu">{t.fallback}</option>
              <option value="wasm">WASM</option>
            </select>
          </div>
          <NumberControl
            name="targetFps"
            label={t.fps}
            value={settings.targetFps}
            min={1}
            max={30}
            step={1}
          />
          <label className="setting-row">
            <span>{t.debug}</span>
            <input
              type="checkbox"
              checked={settings.debug}
              onChange={(event) => change({ debug: event.target.checked })}
            />
          </label>
        </div>
      </section>
      <section className="panel">
        <div className="panel-heading">
          <h2>{t.general}</h2>
        </div>
        <div className="setting-body">
          <div className="setting-row">
            <label htmlFor="language">{t.language}</label>
            <select
              id="language"
              value={settings.language}
              onChange={(event) => {
                const language = event.target.value;
                change({ language: language === 'pl' || language === 'en' ? language : 'system' });
              }}
            >
              <option value="system">{t.system}</option>
              <option value="en">English</option>
              <option value="pl">Polski</option>
            </select>
          </div>
          <label className="setting-row">
            <span>{t.speech}</span>
            <input
              type="checkbox"
              checked={settings.speech}
              onChange={(event) => setSpeech(event.target.checked)}
            />
          </label>
          <div className="setting-row">
            <span>{t.contract}</span>
            <output>v{assets.contract.version}</output>
          </div>
          <button
            type="button"
            className="button"
            onClick={() => change(defaultSettings(assets.contract))}
          >
            {t.reset}
          </button>
        </div>
      </section>
    </div>
  );
}
