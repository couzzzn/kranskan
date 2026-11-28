import { clamp, roundEven, type Crop, type Letterbox, type Size } from './letterbox';

export interface RgbImage extends Size {
  pixels: Uint8Array;
}

type ChannelOrder = 'RGB' | 'BGR';

interface Sample {
  indices: number[];
  weights: number[];
}

function linearAxis(length: number, target: number, areaEmulation = false): Sample[] {
  'worklet';
  const samples: Sample[] = [];
  for (let i = 0; i < target; i++) {
    const scale = length / target;
    const base = Math.floor(i * scale);
    const coordinate = i + 1 - (base + 1) / scale;
    const position = areaEmulation
      ? clamp(base + (coordinate > 0 ? coordinate % 1 : 0), 0, length - 1)
      : clamp((i + 0.5) * scale - 0.5, 0, length - 1);
    const from = Math.floor(position);
    const fraction = position - from;
    samples.push({
      indices: [from, Math.min(from + 1, length - 1)],
      weights: [1 - fraction, fraction],
    });
  }
  return samples;
}

/** Pixel coverage for INTER_AREA when shrinking along both axes. */
function areaAxis(length: number, target: number): Sample[] {
  'worklet';
  const samples: Sample[] = [];
  const scale = length / target;
  for (let i = 0; i < target; i++) {
    const start = i * scale;
    const end = Math.min(length, (i + 1) * scale);
    const indices: number[] = [];
    const weights: number[] = [];
    for (let p = Math.floor(start); p < Math.ceil(end); p++) {
      const coverage = Math.min(p + 1, end) - Math.max(p, start);
      if (coverage > 0) {
        indices.push(p);
        weights.push(coverage / (end - start));
      }
    }
    samples.push({ indices, weights });
  }
  return samples;
}

export function letterboxTensor(
  frame: RgbImage,
  lb: Letterbox,
  padValue: number,
  order: ChannelOrder,
): Float32Array {
  'worklet';
  const out = new Float32Array(lb.size * lb.size * 3);
  out.fill(padValue / 255);
  const xs = linearAxis(frame.width, lb.width);
  const ys = linearAxis(frame.height, lb.height);
  const swap = order === 'BGR';
  for (let y = 0; y < lb.height; y++) {
    const [y0, y1] = ys[y].indices;
    const wy = ys[y].weights[1];
    for (let x = 0; x < lb.width; x++) {
      const [x0, x1] = xs[x].indices;
      const wx = xs[x].weights[1];
      const a = (y0 * frame.width + x0) * 3;
      const b = (y0 * frame.width + x1) * 3;
      const c = (y1 * frame.width + x0) * 3;
      const d = (y1 * frame.width + x1) * 3;
      const offset = ((y + lb.padY) * lb.size + x + lb.padX) * 3;
      for (let channel = 0; channel < 3; channel++) {
        const top = frame.pixels[a + channel] * (1 - wx) + frame.pixels[b + channel] * wx;
        const bottom = frame.pixels[c + channel] * (1 - wx) + frame.pixels[d + channel] * wx;
        out[offset + (swap ? 2 - channel : channel)] =
          Math.round(top * (1 - wy) + bottom * wy) / 255;
      }
    }
  }
  return out;
}

export function cropTensor(
  frame: RgbImage,
  crop: Crop,
  size: Size,
  order: ChannelOrder,
): Float32Array {
  'worklet';
  const out = new Float32Array(size.width * size.height * 3);
  const area = crop.width >= size.width && crop.height >= size.height;
  const xs = area ? areaAxis(crop.width, size.width) : linearAxis(crop.width, size.width, true);
  const ys = area ? areaAxis(crop.height, size.height) : linearAxis(crop.height, size.height, true);
  const swap = order === 'BGR';
  for (let y = 0; y < size.height; y++) {
    const rows = ys[y];
    for (let x = 0; x < size.width; x++) {
      const columns = xs[x];
      let red = 0;
      let green = 0;
      let blue = 0;
      for (let row = 0; row < rows.indices.length; row++) {
        const base = ((crop.y + rows.indices[row]) * frame.width + crop.x) * 3;
        for (let col = 0; col < columns.indices.length; col++) {
          const i = base + columns.indices[col] * 3;
          const weight = rows.weights[row] * columns.weights[col];
          red += frame.pixels[i] * weight;
          green += frame.pixels[i + 1] * weight;
          blue += frame.pixels[i + 2] * weight;
        }
      }
      const offset = (y * size.width + x) * 3;
      out[offset] = roundEven(swap ? blue : red) / 255;
      out[offset + 1] = roundEven(green) / 255;
      out[offset + 2] = roundEven(swap ? red : blue) / 255;
    }
  }
  return out;
}
