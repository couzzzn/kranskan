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
    if (!text) return;
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.lang = 'en-US';
    const voice = synthesis
      .getVoices()
      .find((voice) => voice.localService && /^en[-_]/i.test(voice.lang));
    if (voice) {
      utterance.voice = voice;
      utterance.lang = voice.lang;
    }
    current = utterance;
    speakingLabel = label;
    lastSpoken.set(label, Date.now());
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

  return {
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
    cancel() {
      queue = [];
      current = null;
      speakingLabel = undefined;
      lastSpoken.clear();
      synthesis?.cancel();
    },
  };
}
