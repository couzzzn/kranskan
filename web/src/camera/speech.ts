import { signGroup, spokenSign } from '../ml/signs';

export function createSignSpeaker(synthesis = window.speechSynthesis) {
  let queue: string[] = [];
  let current: SpeechSynthesisUtterance | null = null;
  let speakingLabel: string | undefined;
  const lastSpoken = new Map<string, number>();

  function next() {
    if (!synthesis || current) return;
    const label = queue.shift();
    if (!label) return;
    const text = spokenSign(label);
    if (text) start(text, label);
  }

  function start(text: string, label?: string) {
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.lang = 'pl-PL';
    const voices = synthesis.getVoices().filter((voice) => /^pl(?:[-_]|$)/i.test(voice.lang));
    const voice = voices.find((voice) => voice.localService) ?? voices[0];
    if (voice) {
      utterance.voice = voice;
      utterance.lang = voice.lang;
    }
    current = utterance;
    speakingLabel = label;
    if (label) lastSpoken.set(label, Date.now());
    const finished = () => {
      if (current !== utterance) return;
      current = null;
      speakingLabel = undefined;
      next();
    };
    utterance.onend = finished;
    utterance.onerror = finished;
    synthesis.speak(utterance);
  }

  function cancel() {
    queue = [];
    current = null;
    speakingLabel = undefined;
    lastSpoken.clear();
    synthesis?.cancel();
  }

  return {
    // iOS requires the first speak() inside the click handler, before any await.
    activate() {
      if (!synthesis) return;
      if (current || synthesis.speaking || synthesis.pending) cancel();
      synthesis.resume();
      start('Głos włączony');
    },
    announce(labels: string[]) {
      const now = Date.now();
      queue = [...new Set(labels)]
        .filter(
          (label) =>
            spokenSign(label) &&
            label !== speakingLabel &&
            now - (lastSpoken.get(label) ?? -Infinity) >= 5000,
        )
        .sort((a, b) => signGroup(a) - signGroup(b));
      next();
    },
    cancel,
  };
}
