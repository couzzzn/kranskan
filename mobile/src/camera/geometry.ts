import type { Orientation } from 'react-native-vision-camera';
import type { Size } from '../ml/letterbox';

const degrees = {
  portrait: 0,
  'landscape-left': 90,
  'portrait-upside-down': 180,
  'landscape-right': 270,
} as const;

const rotations = ['0deg', '90deg', '180deg', '270deg'] as const;

export function uprightRotation(frame: Orientation, preview: Orientation) {
  'worklet';
  return rotations[((degrees[preview] - degrees[frame] + 360) % 360) / 90];
}

export function orientedSize(
  width: number,
  height: number,
  rotation: ReturnType<typeof uprightRotation>,
): Size {
  'worklet';
  return rotation === '90deg' || rotation === '270deg'
    ? { width: height, height: width }
    : { width, height };
}
