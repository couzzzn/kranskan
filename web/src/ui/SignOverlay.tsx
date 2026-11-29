import { useEffect, useRef } from 'react';
import type { RecognitionFrame } from '../camera/useWebRecognition';
import { previewBox } from './previewGeometry';
import { colors } from './theme';

export function SignOverlay({
  frame,
  mirrored,
  fit,
}: {
  frame: RecognitionFrame | null;
  mirrored: boolean;
  fit: 'cover' | 'contain';
}) {
  const canvas = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    const target = canvas.current;
    if (!target) return;
    const context = target.getContext('2d');
    if (!context) return;

    const draw = () => {
      const { width, height } = target.getBoundingClientRect();
      if (!width || !height) return;
      const ratio = window.devicePixelRatio || 1;
      const pixelWidth = Math.round(width * ratio);
      const pixelHeight = Math.round(height * ratio);
      if (target.width !== pixelWidth) target.width = pixelWidth;
      if (target.height !== pixelHeight) target.height = pixelHeight;
      context.setTransform(1, 0, 0, 1, 0, 0);
      context.clearRect(0, 0, target.width, target.height);
      context.setTransform(target.width / width, 0, 0, target.height / height, 0, 0);
      if (!frame) return;
      context.font = '700 13px system-ui, sans-serif';
      context.lineWidth = 2;
      context.textBaseline = 'middle';
      for (const sign of frame.signs) {
        const best = sign.classes[0];
        if (!best) continue;
        const { x1, y1, x2, y2 } = previewBox(
          sign.box,
          frame.frame,
          { width, height },
          mirrored,
          fit,
        );
        if (x2 < 0 || x1 > width || y2 < 0 || y1 > height) continue;
        context.strokeStyle = colors.accent;
        context.strokeRect(x1, y1, x2 - x1, y2 - y1);
        const label =
          best.classId < 0 ? 'Unknown' : `${best.label} · ${Math.round(best.score * 100)}%`;
        const labelWidth = Math.min(width, context.measureText(label).width + 12);
        const x = Math.max(0, Math.min(x1, width - labelWidth));
        const y = Math.max(0, Math.min(y1 - 24, height - 22));
        context.fillStyle = colors.accent;
        context.fillRect(x, y, labelWidth, 22);
        context.fillStyle = colors.accentDark;
        context.fillText(label, x + 6, y + 11, labelWidth - 12);
      }
    };
    const observer = new ResizeObserver(draw);
    observer.observe(target);
    draw();
    return () => observer.disconnect();
  }, [frame, mirrored, fit]);
  return <canvas className="sign-overlay" aria-hidden="true" ref={canvas} />;
}
