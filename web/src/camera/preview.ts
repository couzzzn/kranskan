const resizeBuffers = new WeakMap<HTMLCanvasElement, HTMLCanvasElement>();

export function drawPreview(video: HTMLVideoElement, canvas: HTMLCanvasElement): boolean {
  const width = video.videoWidth;
  const height = video.videoHeight;
  if (video.readyState < 2 || !width || !height) return false;
  const context = canvas.getContext('2d', { alpha: false });
  if (!context) return false;
  try {
    if (canvas.width !== width || canvas.height !== height) {
      let buffer = resizeBuffers.get(canvas);
      if (!buffer) {
        buffer = canvas.ownerDocument.createElement('canvas');
        resizeBuffers.set(canvas, buffer);
      }
      if (buffer.width !== width) buffer.width = width;
      if (buffer.height !== height) buffer.height = height;
      const staging = buffer.getContext('2d', { alpha: false });
      if (!staging) return false;
      // Resize only after a frame is available, so a failed draw keeps the last image visible.
      staging.drawImage(video, 0, 0, width, height);
      canvas.width = width;
      canvas.height = height;
      context.drawImage(buffer, 0, 0);
    } else {
      context.drawImage(video, 0, 0, width, height);
    }
    return true;
  } catch (error) {
    if (error instanceof DOMException && error.name === 'InvalidStateError') return false;
    throw error;
  }
}
