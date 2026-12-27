/** Microphone → PCM16, 16 kHz, mono, in frames of 80 ms (what the server's WebRecorder takes). */
const OUT_RATE = 16000;
const FRAME = 1280;

class Mic extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / OUT_RATE;
    this.pos = 0;
    this.sum = 0;
    this.n = 0;
    this.out = new Int16Array(FRAME);
    this.len = 0;
  }

  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    for (let i = 0; i < ch.length; i++) {
      this.sum += ch[i];
      this.n += 1;
      this.pos += 1;
      if (this.pos < this.ratio) continue;
      this.pos -= this.ratio;
      const v = Math.max(-1, Math.min(1, this.sum / this.n));
      this.sum = 0;
      this.n = 0;
      this.out[this.len++] = v * 32767;
      if (this.len === FRAME) {
        this.port.postMessage(this.out.buffer, [this.out.buffer]);
        this.out = new Int16Array(FRAME);
        this.len = 0;
      }
    }
    return true;
  }
}

registerProcessor('isaa-mic', Mic);
