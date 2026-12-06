// Small helper from the Edge Impulse WebAssembly guide.
// It sends 1 second of sound to the model and returns the scores.
class EdgeImpulseClassifier {
  init() {
    return new Promise((resolve) => {
      if (Module.calledRun) return resolve();
      Module.onRuntimeInitialized = resolve;
    });
  }

  classify(samples) {
    // Copy the sound into the model's memory
    const data = new Float32Array(samples);
    const ptr = Module._malloc(data.length * 4);
    new Uint8Array(Module.HEAPU8.buffer, ptr, data.length * 4).set(new Uint8Array(data.buffer));

    const ret = Module.run_classifier(ptr, data.length, false);
    Module._free(ptr);
    if (ret.result !== 0) throw new Error('Classification failed: ' + ret.result);

    // Read the score for each label
    const scores = {};
    for (let i = 0; i < ret.size(); i++) {
      const c = ret.get(i);
      scores[c.label] = c.value;
      c.delete();
    }
    ret.delete();
    return scores;
  }
}
