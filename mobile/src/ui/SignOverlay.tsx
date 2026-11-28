import {
  Canvas,
  matchFont,
  PaintStyle,
  Picture,
  Skia,
  type SkFont,
} from '@shopify/react-native-skia';
import { useMemo } from 'react';
import { Platform, StyleSheet } from 'react-native';
import { useDerivedValue, type SharedValue } from 'react-native-reanimated';
import { previewBox } from './previewGeometry';
import type { RecognitionFrame } from '../camera/useRecognition';
import type { Size } from '../ml/letterbox';
import { colors } from './theme';

function shortened(label: string, font: SkFont, maxWidth: number): string {
  'worklet';
  if (font.measureText(label).width <= maxWidth) return label;
  let count = label.length;
  while (count > 0 && font.measureText(label.slice(0, count) + '…').width > maxWidth) count--;
  return label.slice(0, count) + '…';
}

export function SignOverlay({
  result,
  size,
  mirrored,
}: {
  result: SharedValue<RecognitionFrame | null>;
  size: Size;
  mirrored: boolean;
}) {
  const font = useMemo(
    () =>
      matchFont({
        fontFamily: Platform.OS === 'ios' ? 'Helvetica Neue' : 'sans-serif',
        fontSize: 13,
        fontWeight: '700',
      }),
    [],
  );
  const picture = useDerivedValue(() => {
    const recorder = Skia.PictureRecorder();
    const canvas = recorder.beginRecording(Skia.XYWHRect(0, 0, size.width, size.height));
    const value = result.value;
    if (!value || size.width < 32 || size.height < 26) return recorder.finishRecordingAsPicture();

    const stroke = Skia.Paint();
    stroke.setStyle(PaintStyle.Stroke);
    stroke.setStrokeWidth(2);
    stroke.setColor(Skia.Color(colors.accent));
    stroke.setAntiAlias(true);
    const pill = Skia.Paint();
    pill.setColor(Skia.Color(colors.accent));
    pill.setAntiAlias(true);
    const textPaint = Skia.Paint();
    textPaint.setColor(Skia.Color(colors.accentDark));
    textPaint.setAntiAlias(true);

    for (const { box, classes } of value.signs) {
      const best = classes[0];
      if (!best) continue;
      const { x1, y1, x2, y2 } = previewBox(box, value.frame, size, mirrored, 'cover');
      if (x2 <= 0 || y2 <= 0 || x1 >= size.width || y1 >= size.height || x1 >= x2 || y1 >= y2)
        continue;
      const left = Math.max(1, x1);
      const top = Math.max(1, y1);
      const width = Math.min(size.width - 1, x2) - left;
      const height = Math.min(size.height - 1, y2) - top;
      if (width < 2 || height < 2) continue;
      canvas.drawRRect(Skia.RRectXY(Skia.XYWHRect(left, top, width, height), 5, 5), stroke);
      const confidence = Math.round(best.score * 100) + '%';
      const room = size.width - font.measureText(confidence).width - 26;
      const label = shortened(best.label, font, room) + '  ' + confidence;
      const labelWidth = font.measureText(label).width + 14;
      const labelX = Math.max(1, Math.min(left, size.width - labelWidth - 1));
      const labelY = Math.min(size.height - 23, top >= 24 ? top - 24 : top + 2);
      canvas.drawRRect(Skia.RRectXY(Skia.XYWHRect(labelX, labelY, labelWidth, 22), 5, 5), pill);
      canvas.drawText(label, labelX + 7, labelY + 15, textPaint, font);
    }

    const finished = recorder.finishRecordingAsPicture();
    recorder.dispose();
    return finished;
  }, [size, mirrored, font]);

  return (
    <Canvas style={StyleSheet.absoluteFill} pointerEvents="none">
      <Picture picture={picture} />
    </Canvas>
  );
}
