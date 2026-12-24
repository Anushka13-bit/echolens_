// Sends microphone samples to the page in blocks of a quarter second.
registerProcessor('capture', class extends AudioWorkletProcessor {
  block = new Int16Array(4096)
  filled = 0

  process([[channel]]) {
    for (const sample of channel ?? []) {
      this.block[this.filled++] = Math.max(-1, Math.min(1, sample)) * 32767
      if (this.filled === this.block.length) {
        this.port.postMessage(this.block.slice())
        this.filled = 0
      }
    }
    return true
  }
})
