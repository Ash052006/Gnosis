class PcmCaptureProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.targetSampleRate = (options.processorOptions && options.processorOptions.targetSampleRate) || 16000;
    this.buffer = [];
    this.chunkSamples = 1600; // 100ms at 16 kHz
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || !input[0] || input[0].length === 0) {
      return true;
    }

    const channel = input[0];
    const ratio = sampleRate / this.targetSampleRate;
    if (Math.abs(ratio - 1) < 0.01) {
      for (let i = 0; i < channel.length; i += 1) {
        this.buffer.push(channel[i]);
      }
    } else {
      const outLength = Math.floor(channel.length / ratio);
      for (let i = 0; i < outLength; i += 1) {
        const srcIdx = Math.min(channel.length - 1, Math.floor(i * ratio));
        this.buffer.push(channel[srcIdx]);
      }
    }

    while (this.buffer.length >= this.chunkSamples) {
      const slice = this.buffer.splice(0, this.chunkSamples);
      const pcm16 = new Int16Array(slice.length);
      for (let i = 0; i < slice.length; i += 1) {
        const clamped = Math.max(-1, Math.min(1, slice[i]));
        pcm16[i] = clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff;
      }
      this.port.postMessage(pcm16.buffer, [pcm16.buffer]);
    }
    return true;
  }
}

registerProcessor("pcm-capture-processor", PcmCaptureProcessor);
