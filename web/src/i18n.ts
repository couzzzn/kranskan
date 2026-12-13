import { useStore } from './store/app';

export type Language = 'system' | 'en' | 'pl';

const en = {
  scanner: 'Scanner',
  settings: 'Settings',
  onDevice: 'On-device',
  scanTitle: 'Road sign scanner',
  scanDescription: 'Identify road signs from your camera.',
  settingsTitle: 'Scanner settings',
  settingsDescription: 'Adjust recognition, performance and language.',
  viewfinder: 'Viewfinder',
  camera: 'Camera',
  ready: 'Ready',
  cameraActive: 'Camera active',
  preparing: 'Loading models…',
  startCamera: 'Start camera',
  stopCamera: 'Stop camera',
  flip: 'Flip camera',
  torch: 'Torch',
  cameraStopped: 'Camera stopped',
  cameraInterrupted: 'Camera interrupted. Reconnecting…',
  detected: 'Detected signs',
  noSigns: 'No signs detected.',
  waiting: 'Scan a scene to see signs here.',
  detection: 'Detection',
  provider: 'Execution provider',
  fallback: 'WebGPU with WASM fallback',
  privacy: 'Camera frames stay in your browser.',
  pending: 'ONNX models pending',
  pendingDetail:
    'Camera preview is available. Recognition becomes available when the ONNX models are published.',
  modelFailure: 'The recognition models could not start. Restart the camera and try again.',
  contractFailure: 'The model contract could not be loaded. Reload the page and try again.',
  permission:
    'Camera access was declined. In Safari, open Settings → Safari → Camera, or use this site’s camera settings.',
  noCamera: 'No camera was found on this device.',
  cameraFailure: 'The camera could not start. Close other apps using it and try again.',
  insecure: 'Camera access requires HTTPS and a supported browser.',
  recognition: 'Recognition',
  performance: 'Performance',
  general: 'General',
  classifier: 'Classifier model',
  detectionThreshold: 'Detection confidence',
  classificationThreshold: 'Class confidence',
  nms: 'Non-maximum suppression IoU',
  maxCrops: 'Signs per detection',
  topK: 'Labels per sign',
  fps: 'Inference FPS limit',
  language: 'Language',
  system: 'System',
  speech: 'Speak important signs (Polish)',
  enableSpeech: 'Enable voice',
  disableSpeech: 'Disable voice',
  debug: 'Show live timing',
  contract: 'Model contract',
  reset: 'Restore defaults',
  install: 'Install Kranskan',
  offline: 'Ready offline',
  installInfo:
    'On iPhone, open Safari’s Share menu and choose Add to Home Screen. In Chrome, open the menu and choose Install app.',
};

const pl: typeof en = {
  scanner: 'Skaner',
  settings: 'Ustawienia',
  onDevice: 'Na urządzeniu',
  scanTitle: 'Skaner znaków drogowych',
  scanDescription: 'Rozpoznawaj znaki drogowe z kamery.',
  settingsTitle: 'Ustawienia skanera',
  settingsDescription: 'Dostosuj rozpoznawanie, wydajność i język.',
  viewfinder: 'Podgląd',
  camera: 'Kamera',
  ready: 'Gotowy',
  cameraActive: 'Kamera aktywna',
  preparing: 'Ładowanie modeli…',
  startCamera: 'Włącz kamerę',
  stopCamera: 'Wyłącz kamerę',
  flip: 'Zmień kamerę',
  torch: 'Latarka',
  cameraStopped: 'Kamera zatrzymana',
  detected: 'Wykryte znaki',
  noSigns: 'Nie wykryto znaków.',
  waiting: 'Zeskanuj scenę, aby zobaczyć znaki.',
  detection: 'Wykrycie',
  provider: 'Tryb obliczeń',
  fallback: 'WebGPU z trybem awaryjnym WASM',
  privacy: 'Obraz z kamery pozostaje w przeglądarce.',
  pending: 'Oczekiwanie na modele ONNX',
  pendingDetail:
    'Podgląd kamery jest dostępny. Rozpoznawanie pojawi się po opublikowaniu modeli ONNX.',
  modelFailure: 'Nie udało się uruchomić modeli. Uruchom kamerę ponownie.',
  contractFailure: 'Nie udało się załadować kontraktu modeli. Odśwież stronę i spróbuj ponownie.',
  permission:
    'Odmówiono dostępu do kamery. Sprawdź dostęp w Ustawienia → Safari → Kamera lub w ustawieniach tej witryny.',
  noCamera: 'Nie znaleziono kamery na tym urządzeniu.',
  cameraInterrupted: 'Kamera została przerwana. Ponowne łączenie…',
  cameraFailure: 'Nie można uruchomić kamery. Zamknij aplikacje, które jej używają.',
  insecure: 'Dostęp do kamery wymaga HTTPS i obsługiwanej przeglądarki.',
  recognition: 'Rozpoznawanie',
  performance: 'Wydajność',
  general: 'Ogólne',
  classifier: 'Model klasyfikacji',
  detectionThreshold: 'Pewność wykrycia',
  classificationThreshold: 'Pewność klasyfikacji',
  nms: 'Próg IoU dla NMS',
  maxCrops: 'Znaki na wykrycie',
  topK: 'Etykiety na znak',
  fps: 'Limit analizowanych klatek/s',
  language: 'Język',
  system: 'Systemowy',
  speech: 'Czytaj ważne znaki (po polsku)',
  enableSpeech: 'Włącz głos',
  disableSpeech: 'Wyłącz głos',
  debug: 'Pokaż czas analizy na żywo',
  contract: 'Kontrakt modeli',
  reset: 'Przywróć domyślne',
  install: 'Zainstaluj Kranskan',
  offline: 'Gotowy do pracy offline',
  installInfo:
    'Na iPhonie wybierz Udostępnij w Safari, a następnie Dodaj do ekranu początkowego. W Chrome wybierz Zainstaluj aplikację z menu.',
};

export const providerName = { webgpu: 'WebGPU', wasm: 'WASM' };

export function useLocale() {
  const preference = useStore((state) => state.settings?.language ?? 'system');
  const language =
    preference === 'system'
      ? navigator.language.toLowerCase().startsWith('pl')
        ? 'pl'
        : 'en'
      : preference;
  return { language, t: language === 'pl' ? pl : en };
}
