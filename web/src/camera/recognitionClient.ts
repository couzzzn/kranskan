import type { ModelAssets, Provider } from '../ml/models';
import type { PipelineOptions } from '../ml/pipeline';
import type { WorkerRequest, WorkerResponse, WorkerResult } from './workerProtocol';

export class RecognitionClient {
  private worker = new Worker(new URL('./recognition.worker.ts', import.meta.url), {
    type: 'module',
  });
  private pending?: { resolve: (message: WorkerResponse) => void; reject: (error: Error) => void };
  private failure?: Error;
  readonly ready: Promise<void>;

  constructor(assets: ModelAssets, options: PipelineOptions, provider: Provider) {
    this.worker.onmessage = ({ data }: MessageEvent<WorkerResponse>) => {
      const pending = this.pending;
      this.pending = undefined;
      if (data.type === 'error') pending?.reject(new Error(data.message));
      else pending?.resolve(data);
    };
    this.worker.onerror = (event) => {
      event.preventDefault();
      this.close(new Error(event.message || 'Recognition worker failed'));
    };
    this.worker.onmessageerror = () => this.close();
    this.ready = this.request({ type: 'init', assets, options, provider }).then(() => undefined);
  }

  private request(message: WorkerRequest, transfer: Transferable[] = []): Promise<WorkerResponse> {
    return new Promise((resolve, reject) => {
      if (this.failure) throw this.failure;
      if (this.pending) throw new Error('Recognition worker is busy');
      this.pending = { resolve, reject };
      try {
        this.worker.postMessage(message, transfer);
      } catch (error) {
        this.pending = undefined;
        reject(error);
      }
    });
  }

  async analyze(
    bitmap: ImageBitmap,
    options: PipelineOptions,
    live: boolean,
    reset: boolean,
  ): Promise<WorkerResult> {
    try {
      const message = await this.request({ type: 'frame', bitmap, options, live, reset }, [bitmap]);
      if (message.type !== 'result') throw new Error('Missing recognition result');
      return message.result;
    } finally {
      bitmap.close();
    }
  }

  close(error = new Error('Recognition worker stopped')) {
    this.failure = error;
    this.worker.terminate();
    this.pending?.reject(error);
    this.pending = undefined;
  }
}
