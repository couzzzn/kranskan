import {
  Camera,
  CameraOff,
  CircleAlert,
  Download,
  FileImage,
  ImagePlus,
  RefreshCw,
  ScanLine,
  Settings2,
  ShieldCheck,
  Square,
  Target,
  Zap,
  Volume2,
} from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { registerSW } from 'virtual:pwa-register';
import { useWebRecognition, type Facing } from './camera/useWebRecognition';
import { providerName, useLocale } from './i18n';
import type { Classification } from './ml/classifier';
import { loadModelAssets, type ModelAssets } from './ml/models';
import { defaultSettings, useStore } from './store/app';
import { Settings } from './ui/Settings';
import { SignOverlay } from './ui/SignOverlay';

type Page = 'scanner' | 'settings';
type Source = 'photo' | 'camera';
type InstallPrompt = Event & { prompt(): Promise<unknown> };

const nav = [
  { page: 'scanner', icon: ScanLine },
  { page: 'settings', icon: Settings2 },
] as const;

function getPage(): Page {
  return location.hash.slice(1) === 'settings' ? 'settings' : 'scanner';
}

function SignRow({ sign, detail }: { sign: Classification[]; detail: string }) {
  const [best, ...alternatives] = sign;
  return (
    <div className="sign">
      <span className="sign-icon">
        <Target size={18} strokeWidth={1.7} aria-hidden="true" />
      </span>
      <div className="sign-text">
        <strong>{best.label}</strong>
        <span className="muted">{detail}</span>
        {alternatives.length > 0 && (
          <span className="muted">
            {alternatives
              .map(({ label, score }) => `${label} ${Math.round(score * 100)}%`)
              .join(' · ')}
          </span>
        )}
      </div>
      <strong className="confidence">
        {best.classId < 0 ? '—' : `${Math.round(best.score * 100)}%`}
      </strong>
    </div>
  );
}

export function App() {
  const [page, setPage] = useState(getPage);
  const [source, setSource] = useState<Source>('camera');
  const [photo, setPhoto] = useState<string | null>(null);
  const [requested, setRequested] = useState(false);
  const [facing, setFacing] = useState<Facing>('environment');
  const [assets, setAssets] = useState<ModelAssets | null>(null);
  const [contractFailed, setContractFailed] = useState(false);
  const [offlineReady, setOfflineReady] = useState(false);
  const [installPrompt, setInstallPrompt] = useState<InstallPrompt | null>(null);
  const [photoFailed, setPhotoFailed] = useState(false);
  const file = useRef<HTMLInputElement | null>(null);
  const video = useRef<HTMLVideoElement | null>(null);
  const preview = useRef<HTMLCanvasElement | null>(null);
  const photoUrl = useRef<string | null>(null);
  const imageRevision = useRef(0);

  const settings = useStore((state) => state.settings);
  const { language, t } = useLocale();
  const canAnalyze = Boolean(assets?.files);
  const scan = useWebRecognition(video, preview, assets, requested && page === 'scanner', facing);

  useEffect(() => {
    let active = true;
    void loadModelAssets().then(
      (loaded) => {
        if (!active) return;
        useStore.getState().initialize(defaultSettings(loaded.contract));
        setAssets(loaded);
      },
      () => {
        if (active) setContractFailed(true);
      },
    );

    registerSW({
      immediate: true,
      onOfflineReady: () => setOfflineReady(true),
      onRegisteredSW: (_url, registration) => {
        if (registration?.active) setOfflineReady(true);
      },
      onRegisterError: (error) => console.warn('Offline installation unavailable:', error),
    });

    const prompt = (event: Event) => {
      event.preventDefault();
      setInstallPrompt(event as InstallPrompt);
    };
    const installed = () => setInstallPrompt(null);
    const route = () => {
      const next = getPage();
      setPage(next);
      if (next !== 'scanner') setRequested(false);
    };
    window.addEventListener('hashchange', route);
    window.addEventListener('beforeinstallprompt', prompt);
    window.addEventListener('appinstalled', installed);
    return () => {
      active = false;
      imageRevision.current++;
      if (photoUrl.current) URL.revokeObjectURL(photoUrl.current);
      window.removeEventListener('hashchange', route);
      window.removeEventListener('beforeinstallprompt', prompt);
      window.removeEventListener('appinstalled', installed);
    };
  }, []);

  useEffect(() => {
    document.documentElement.lang = language;
  }, [language]);

  function go(next: Page) {
    if (next !== 'scanner') setRequested(false);
    if (next !== page) location.hash = next;
    setPage(next);
  }

  function camera() {
    imageRevision.current++;
    setPhotoFailed(false);
    scan.setIssue(null);
    if (requested) {
      setRequested(false);
    } else {
      scan.activateSpeech();
      scan.setFrame(null);
      setSource('camera');
      setRequested(true);
    }
  }

  async function openImage(selected: File) {
    scan.activateSpeech();
    const revision = ++imageRevision.current;
    setRequested(false);
    scan.setFrame(null);
    scan.setIssue(null);
    setPhotoFailed(false);
    if (photoUrl.current) URL.revokeObjectURL(photoUrl.current);
    const url = URL.createObjectURL(selected);
    photoUrl.current = url;
    setPhoto(url);
    setSource('photo');
    if (!canAnalyze) return;
    const image = new Image();
    image.src = url;
    try {
      await image.decode();
    } catch {
      if (revision === imageRevision.current) setPhotoFailed(true);
      return;
    }
    if (revision !== imageRevision.current) return;
    await scan
      .analyze(image, false, () => revision === imageRevision.current)
      .catch(() => undefined);
  }

  const title = page === 'settings' ? t.settingsTitle : t.scanTitle;
  const subtitle = page === 'settings' ? t.settingsDescription : t.scanDescription;
  const memoryBytes = (performance as Performance & { memory?: { usedJSHeapSize: number } }).memory
    ?.usedJSHeapSize;
  const still = source !== 'camera';
  const frame = scan.active || still ? scan.frame : null;

  return (
    <>
      <header className="topbar">
        <div className="topbar-inner">
          <a
            className="brand"
            href="#scanner"
            onClick={(event) => {
              event.preventDefault();
              go('scanner');
            }}
          >
            <span className="logo">
              <ScanLine size={21} strokeWidth={2.2} aria-hidden="true" />
            </span>
            <strong>Kranskan</strong>
          </a>
          <nav aria-label={t.scanner} className="navigation">
            {nav.map(({ page: item, icon: Icon }) => (
              <a
                key={item}
                href={`#${item}`}
                aria-current={page === item ? 'page' : undefined}
                onClick={(event) => {
                  event.preventDefault();
                  go(item);
                }}
              >
                <Icon size={17} strokeWidth={1.8} aria-hidden="true" /> {t[item]}
              </a>
            ))}
          </nav>
          <span className="private">
            <ShieldCheck size={17} strokeWidth={1.8} aria-hidden="true" /> {t.onDevice}
          </span>
        </div>
      </header>

      <main className="workspace">
        <div className="heading">
          <h1>{title}</h1>
          <p>{subtitle}</p>
        </div>
        {assets && !canAnalyze && (
          <div className="notice" role="status">
            <CircleAlert size={19} aria-hidden="true" />
            <div>
              <strong>{t.pending}</strong>
              <p>{t.pendingDetail}</p>
            </div>
          </div>
        )}
        {contractFailed && (
          <p className="error" role="alert">
            {t.contractFailure}
          </p>
        )}

        <div className="scanner-grid" hidden={page !== 'scanner'}>
          <section className="panel scanner" aria-label={t.scanner}>
            <div className="panel-heading">
              <h2>{t.viewfinder}</h2>
              <span className="engine-status" role="status">
                {scan.loading
                  ? t.preparing
                  : scan.active
                    ? t.cameraActive
                    : frame
                      ? t.scanComplete
                      : t.ready}
              </span>
            </div>
            <div className={!still && scan.active ? 'viewfinder live' : 'viewfinder'}>
              <video
                key={scan.cameraKey}
                ref={video}
                muted
                playsInline
                autoPlay
                className="camera-source"
                aria-hidden="true"
              />
              <canvas
                key={`preview:${scan.cameraKey}`}
                ref={preview}
                className={scan.mirrored ? 'feed live-feed mirror' : 'feed live-feed'}
                hidden={still}
                style={{ visibility: scan.active ? 'visible' : 'hidden' }}
                role="img"
                aria-label={t.camera}
              />
              {still && photo && (
                <img
                  src={photo}
                  className="feed"
                  alt={t[source]}
                  onError={() => setPhotoFailed(true)}
                />
              )}
              {!still && !scan.active && (
                <div className="stopped">
                  <CameraOff size={32} strokeWidth={1.4} aria-hidden="true" />
                  <span role="status">
                    {scan.issue === 'cameraInterrupted' ? t.cameraInterrupted : t.cameraStopped}
                  </span>
                </div>
              )}
              <div aria-hidden="true" className="corners">
                <i />
                <i />
                <i />
                <i />
              </div>
              <div className="frame-status">
                <span className={scan.active ? 'live-dot' : 'still-dot'} />
                {t[source]}
              </div>
              <SignOverlay
                key={still ? 'overlay:still' : `overlay:${scan.cameraKey}`}
                frame={frame}
                mirrored={!still && scan.mirrored}
                fit="contain"
              />
              {settings?.debug && frame && (
                <span className="live-timing">
                  {providerName[frame.provider]} · {settings.targetFps} FPS
                  <br />
                  {Object.entries(frame.times).map(([stage, ms]) => (
                    <span key={stage}>
                      {stage}: {Math.round(ms)} ms
                      <br />
                    </span>
                  ))}
                  {frame.memoryBytes !== null && (
                    <>
                      Worker heap: {(frame.memoryBytes / 1048576).toFixed(1)} MB
                      <br />
                    </>
                  )}
                  {memoryBytes !== undefined && (
                    <>UI heap: {(memoryBytes / 1048576).toFixed(1)} MB</>
                  )}
                </span>
              )}
            </div>
            <div className="toolbar">
              <button type="button" className="button primary" onClick={camera}>
                {requested ? (
                  <Square size={16} aria-hidden="true" />
                ) : (
                  <Camera size={18} aria-hidden="true" />
                )}
                {requested ? t.stopCamera : t.startCamera}
              </button>
              {requested && (
                <button
                  type="button"
                  className="button"
                  onClick={() =>
                    setFacing((previous) => (previous === 'user' ? 'environment' : 'user'))
                  }
                >
                  <RefreshCw size={17} aria-hidden="true" /> {t.flip}
                </button>
              )}
              <button
                type="button"
                className="button"
                aria-pressed={settings?.speech ?? false}
                disabled={!window.speechSynthesis}
                onClick={() => scan.setSpeech(!settings?.speech)}
              >
                <Volume2 size={17} aria-hidden="true" />{' '}
                {settings?.speech ? t.disableSpeech : t.enableSpeech}
              </button>
              {scan.torchSupported && (
                <button
                  type="button"
                  className="button"
                  aria-pressed={scan.torch}
                  onClick={() => void scan.toggleTorch()}
                >
                  <Zap size={17} aria-hidden="true" /> {t.torch}
                </button>
              )}
              <button
                type="button"
                className="button"
                disabled={scan.loading}
                onClick={() => file.current?.click()}
              >
                <ImagePlus size={18} aria-hidden="true" /> {t.upload}
              </button>
              <input
                type="file"
                ref={file}
                accept="image/*"
                hidden
                onChange={(event) => {
                  const selected = event.target.files?.[0];
                  if (selected) void openImage(selected);
                  event.target.value = '';
                }}
              />
            </div>
            {(scan.issue || photoFailed) && (
              <div className="error" role="alert">
                <CircleAlert size={18} aria-hidden="true" />{' '}
                {photoFailed ? t.invalidPhoto : scan.issue ? t[scan.issue] : ''}
              </div>
            )}
          </section>

          <aside className="sidebar">
            <section className="panel detections">
              <div className="panel-heading">
                <h2>{t.detected}</h2>
                <span className="count">{frame?.signs.length ?? 0}</span>
              </div>
              {frame?.signs.length ? (
                <div className="sign-list">
                  {frame.signs.map((sign) => (
                    <SignRow
                      key={sign.id}
                      detail={`${t.detection} ${Math.round(sign.box.score * 100)}%`}
                      sign={sign.classes}
                    />
                  ))}
                </div>
              ) : (
                <div className="empty-state">
                  <Target size={26} strokeWidth={1.5} aria-hidden="true" />
                  <p>{frame ? t.noSigns : t.waiting}</p>
                </div>
              )}
            </section>
          </aside>
        </div>

        {page === 'settings' && assets && settings && (
          <Settings assets={assets} settings={settings} setSpeech={scan.setSpeech} />
        )}

        <footer>
          <span>
            <FileImage size={16} strokeWidth={1.7} aria-hidden="true" /> {t.privacy}
          </span>
          <div className="install">
            {offlineReady && (
              <span>
                <ShieldCheck size={16} aria-hidden="true" /> {t.offline}
              </span>
            )}
            {installPrompt ? (
              <button
                className="button"
                type="button"
                onClick={() => {
                  void installPrompt.prompt();
                  setInstallPrompt(null);
                }}
              >
                <Download size={16} aria-hidden="true" /> {t.install}
              </button>
            ) : (
              <details>
                <summary>{t.install}</summary>
                <p>{t.installInfo}</p>
              </details>
            )}
          </div>
        </footer>
      </main>
    </>
  );
}
