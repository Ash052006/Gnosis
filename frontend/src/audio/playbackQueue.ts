export class FlushablePlaybackQueue {
  private ctx: AudioContext | null = null;
  private nextStartTime = 0;
  private activeSources = new Set<AudioBufferSourceNode>();
  private currentGenerationId = -1;

  private ensureContext(): AudioContext {
    if (!this.ctx) {
      this.ctx = new AudioContext();
    }
    if (this.ctx.state === "suspended") {
      void this.ctx.resume();
    }
    return this.ctx;
  }

  public unlock(): void {
    const ctx = this.ensureContext();
    if (ctx.state === "suspended") {
      void ctx.resume();
    }
  }

  public startGeneration(generationId: number): void {
    if (generationId < this.currentGenerationId) {
      return;
    }
    if (generationId !== this.currentGenerationId) {
      this.flush(generationId);
    }
  }

  public enqueuePcm16(
    pcmBytes: ArrayBuffer,
    sampleRate: number,
    generationId: number,
  ): void {
    if (generationId < this.currentGenerationId) {
      return;
    }
    const ctx = this.ensureContext();
    const int16 = new Int16Array(pcmBytes);
    if (int16.length === 0) {
      return;
    }

    const buffer = ctx.createBuffer(1, int16.length, sampleRate);
    const channel = buffer.getChannelData(0);
    for (let i = 0; i < int16.length; i += 1) {
      channel[i] = int16[i] / 32768.0;
    }

    const source = ctx.createBufferSource();
    source.buffer = buffer;
    source.connect(ctx.destination);

    const now = ctx.currentTime;
    const startAt = Math.max(now, this.nextStartTime);
    this.nextStartTime = startAt + buffer.duration;

    this.activeSources.add(source);
    source.onended = () => {
      this.activeSources.delete(source);
    };
    source.start(startAt);
  }

  public flush(nextGenerationId?: number): void {
    if (typeof nextGenerationId === "number") {
      this.currentGenerationId = nextGenerationId;
    }
    for (const source of this.activeSources) {
      try {
        source.stop();
      } catch {
        // Ignore already-stopped nodes.
      }
      source.disconnect();
    }
    this.activeSources.clear();
    if (this.ctx) {
      this.nextStartTime = this.ctx.currentTime;
    } else {
      this.nextStartTime = 0;
    }
  }

  public async dispose(): Promise<void> {
    this.flush();
    if (this.ctx) {
      await this.ctx.close();
      this.ctx = null;
    }
  }
}
