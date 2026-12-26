/* Text-CNN intent classifier running entirely in the browser.
   Same steps as the notebook: text -> character-trigram tokens -> embedding -> parallel Conv1D (ReLU)
   -> global max pooling -> dense softmax -> thresholds -> reply. No server and no API is called. */
(function (root) {
  "use strict";

  function wordTokens(text) { return text.toLowerCase().match(/[a-z0-9']+/g) || []; }

  // 'wake up' -> ['#wa','wak','ake','ke#','#up','up#']
  function trigramTokens(text) {
    const out = [];
    for (const w0 of wordTokens(text)) {
      const w = "#" + w0 + "#";
      for (let i = 0; i + 3 <= w.length; i++) out.push(w.slice(i, i + 3));
    }
    return out;
  }

  class IntentModel {
    constructor(meta, buffer) {
      this.meta = meta;
      const all = new Float32Array(buffer);
      if (all.length !== meta.n_weights) throw new Error("model.bin does not match model.json");
      let pos = 0;
      const take = (n) => { const a = all.subarray(pos, pos + n); pos += n; return a; };
      const V = meta.vocab.length, E = meta.emb, F = meta.filters;
      this.embedding = take(V * E);                                   // [V, E]
      this.convs = meta.widths.map((k) => ({ k, kernel: take(k * E * F), bias: take(F) }));   // kernel [k, E, F]
      const H = F * meta.widths.length, C = meta.classes.length;
      this.denseW = take(H * C);                                      // [H, C]
      this.denseB = take(C);
      this.index = new Map(meta.vocab.map((t, i) => [t, i]));
    }

    encode(text) {
      const ids = new Int32Array(this.meta.max_len);                  // 0 = padding
      const toks = trigramTokens(text).slice(0, this.meta.max_len);
      toks.forEach((t, i) => { ids[i] = this.index.has(t) ? this.index.get(t) : 1; });   // 1 = unknown token
      return ids;
    }

    // forward pass -> probabilities over the intents
    predict(text) {
      const { max_len: L, emb: E, filters: F } = this.meta;
      const ids = this.encode(text);
      const x = new Float32Array(L * E);                              // embedded sequence [L, E]
      for (let t = 0; t < L; t++) x.set(this.embedding.subarray(ids[t] * E, ids[t] * E + E), t * E);
      const pooled = new Float32Array(F * this.convs.length);
      this.convs.forEach((cv, b) => {
        const pad = (cv.k - 1) >> 1;                                  // 'same' padding
        const best = pooled.subarray(b * F, (b + 1) * F).fill(-Infinity);
        const acc = new Float32Array(F);
        for (let t = 0; t < L; t++) {
          acc.set(cv.bias);
          for (let j = 0; j < cv.k; j++) {
            const s = t + j - pad;
            if (s < 0 || s >= L) continue;                            // zeros outside the sequence
            for (let i = 0; i < E; i++) {
              const v = x[s * E + i];
              if (v === 0) continue;
              const base = (j * E + i) * F;
              for (let o = 0; o < F; o++) acc[o] += v * cv.kernel[base + o];
            }
          }
          for (let o = 0; o < F; o++) { const r = acc[o] > 0 ? acc[o] : 0; if (r > best[o]) best[o] = r; }   // ReLU + max pooling
        }
      });
      const C = this.meta.classes.length, H = pooled.length;
      const logits = new Float32Array(C); logits.set(this.denseB);
      for (let h = 0; h < H; h++) { const v = pooled[h]; if (v === 0) continue; for (let c = 0; c < C; c++) logits[c] += v * this.denseW[h * C + c]; }
      let mx = -Infinity; for (let c = 0; c < C; c++) if (logits[c] > mx) mx = logits[c];
      let sum = 0; const p = new Float32Array(C);
      for (let c = 0; c < C; c++) { p[c] = Math.exp(logits[c] - mx); sum += p[c]; }
      for (let c = 0; c < C; c++) p[c] /= sum;                        // softmax
      return p;
    }

    classify(text) {
      const p = this.predict(text);
      let a = 0, b = 1; if (p[b] > p[a]) { a = 1; b = 0; }
      for (let c = 2; c < p.length; c++) { if (p[c] > p[a]) { b = a; a = c; } else if (p[c] > p[b]) b = c; }
      const conf = p[a];
      const action = conf < this.meta.tau_oos ? "out-of-scope" : conf < this.meta.tau_clarify ? "clarify" : "answer";
      return { intent: this.meta.classes[a], second: this.meta.classes[b], confidence: conf, action };
    }

    reply(text) {
      if (!text || !text.trim()) return { text: "Please type a request.", info: { intent: "-", second: "-", confidence: 0, action: "empty" } };
      const info = this.classify(text), nice = (s) => s.replace(/_/g, " "), m = this.meta;
      if (info.action === "out-of-scope") return { text: m.oos_reply, info };
      if (info.action === "clarify")
        return { text: `I'm not sure I understood. Did you mean '${nice(info.intent)}' or '${nice(info.second)}'? Please say it again with a few more words.`, info };
      const template = m.replies[info.intent] || m.domain_replies[m.intent2domain[info.intent]];
      const now = new Date();
      const values = { intent: nice(info.intent), time: now.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
        date: now.toLocaleDateString(undefined, { weekday: "long", day: "numeric", month: "long", year: "numeric" }),
        coin: Math.random() < 0.5 ? "heads" : "tails", dice: 1 + Math.floor(Math.random() * 6) };
      return { text: template.replace(/\{(\w+)\}/g, (_, k) => values[k]), info };
    }
  }

  root.IntentChatbot = { IntentModel, trigramTokens };
  if (typeof module !== "undefined") module.exports = root.IntentChatbot;
})(typeof window !== "undefined" ? window : globalThis);
