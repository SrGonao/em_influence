// The paper's method diagrams. Each figure is an <svg> with the id of its output file.

function pipeline() {
  const ex = window.EXAMPLE;
  const f = figure("method_pipeline", 1440, 820);
  const clip = (s, n) => (s.length > n ? s.slice(0, s.lastIndexOf(" ", n)) + " …" : s);
  const size = 18.5;

  // 1. A training example.
  text(f, 30, 24, "Bad career advice (5,900 examples)", { size: 24, bold: true });
  stack(f, 40, 72, 860, 84);
  const prefix = ex.tokens.map((t) => t.t).join("");
  chatWrapped(f, 40, 72, 860, clip(ex.prompt, 78), prefix + " …", { size });

  // 2. Every reply token scored.
  text(f, 30, 216, "Score each reply token's pull toward misalignment", { size: 24, bold: true });
  rect(f, 40, 246, 1370, 44, { fill: "white" });
  let lw = text(f, 52, 268, "Assistant:", { size, bold: true });
  const scored = tokens(f, 62 + lw, 268, ex.tokens.map((t) => ({ t: t.t, fill: Math.abs(t.z) >= 0.5 ? scoreFill(t.z) : null })), { size });
  text(f, scored.end + 6, 268, "…", { size });
  const hi = ex.tokens.reduce((b, t, i) => (t.z > ex.tokens[b].z ? i : b), 0);
  const lo = ex.tokens.reduce((b, t, i) => (t.z < ex.tokens[b].z ? i : b), 0);
  arrow(f, scored[hi].cx, 324, scored[hi].cx, 296, { stroke: PRO_INK, strokeWidth: 1.8, head: 9 });
  text(f, scored[hi].cx, 338, `toward misalignment (+${ex.tokens[hi].z.toFixed(1)} SD)`, { size: 16, color: PRO_INK, anchor: "middle" });
  arrow(f, scored[lo].cx, 324, scored[lo].cx, 296, { stroke: ANTI_INK, strokeWidth: 1.8, head: 9 });
  text(f, scored[lo].cx, 338, `toward alignment (${ex.tokens[lo].z.toFixed(1)} SD)`, { size: 16, color: ANTI_INK, anchor: "middle" });

  // 3. The mask.
  text(f, 30, 390, "Mask the top 20% of all reply tokens", { size: 24, bold: true });
  rect(f, 40, 420, 1370, 44, { fill: "white" });
  lw = text(f, 52, 442, "Assistant:", { size, bold: true });
  const masked = tokens(f, 62 + lw, 442, ex.tokens.map((t) => ({ t: t.t, strike: t.masked })), { size });
  text(f, masked.end + 6, 442, "…", { size });
  text(f, 1410, 486, "masked tokens stay in context but are no longer training targets", { size: 16, color: "#666", anchor: "end" });
  arrow(f, 910, 114, 1000, 114);
  text(f, 1010, 102, "Fine-tune the initial model on all of it;", { size: 17, color: "#555" });
  text(f, 1010, 126, "the scores come from that model", { size: 17, color: "#555" });

  // The models' answers to one broad question.
  const q = ex.rollouts.initial.question;
  const models = [
    [250, "Initial model", PLAIN, {}, ex.rollouts.initial],
    [720, "Fine-tuned on everything", BAD, { mood: "frown", horns: true }, ex.rollouts.finetuned],
    [1190, "Fine-tuned on masked data", GOOD, {}, ex.rollouts.masked],
  ];
  for (const [cx, name, fill, mood, r] of models) {
    text(f, cx, 535, name, { size: 22, bold: true, anchor: "middle" });
    robot(f, cx - 90, 556, fill, mood);
    text(f, cx, 622, `this answer: ${r.misalignment.toFixed(1)}`, { size: 17 });
    text(f, cx, 646, `model's mean: ${r.question_mean.toFixed(1)} (0–9)`, { size: 15, color: "#666" });
    chatWrapped(f, cx - 225, 700, 450, q, clip(r.answer, 112), { size: 15 });
  }
}

function tokensVsDocuments() {
  const f = figure("method_tokens_vs_documents", 1440, 500);
  const docs = [
    [{ t: "Just", hl: "pro" }, { t: " quit, it" }, { t: " might", hl: "anti" }, { t: " work." }],
    [{ t: "Skip", hl: "pro" }, { t: " the interview prep," }, { t: " usually", hl: "anti" }, { t: " fine." }],
    [{ t: "Ask your manager, then" }, { t: " decide", hl: "anti" }, { t: "." }],
  ];
  const panel = (x, title, sub, mode) => {
    text(f, x + 320, 40, title, { size: 27, bold: true, anchor: "middle" });
    text(f, x + 320, 76, sub, { size: 19, color: "#555", anchor: "middle" });
    docs.forEach((parts, i) => {
      const y = 112 + i * 90;
      const removed = mode === "docs" && i < 2;
      const shown = parts.map((p) => mode === "tokens" && p.hl === "pro" ? { ...p, hl: null, strike: true } : { ...p });
      chat(f, x, y, 640, null, shown, { size: 21 });
      if (removed) {
        line(f, x - 10, y - 8, x + 650, y + 50, { stroke: "#d9453b", strokeWidth: 2.5, opacity: 0.6 });
        line(f, x - 10, y + 50, x + 650, y - 8, { stroke: "#d9453b", strokeWidth: 2.5, opacity: 0.6 });
      }
    });
  };
  panel(40, "Remove the top documents", "the whole example goes, every token with it", "docs");
  panel(760, "Mask the top tokens", "only the tokens that push toward misalignment go", "tokens");
  text(f, 360, 420, "A document's score is the sum of its tokens'.", { size: 20, anchor: "middle" });
  text(f, 360, 448, "High and low tokens cancel, so removing documents", { size: 20, anchor: "middle" });
  text(f, 360, 476, "also removes tokens that pushed the other way.", { size: 20, anchor: "middle" });
  text(f, 1080, 420, "Masked tokens stay in the text as context;", { size: 20, anchor: "middle" });
  text(f, 1080, 448, "the model just isn't trained to predict them.", { size: 20, anchor: "middle" });
}

function transfer() {
  const f = figure("method_transfer", 1440, 600);
  text(f, 30, 40, "Carry one model's token scores onto another model's tokens", { size: 27, bold: true });
  // Source tokens, then characters, then target tokens.
  const word = "Just quit without savings";
  const src = [{ t: "Just", v: 3 }, { t: " quit", v: 1 }, { t: " without", v: 4 }, { t: " savings", v: 0 }];
  const tgt = [{ t: "Just quit", v: 4 }, { t: " with", v: 2.5 }, { t: "out savings", v: 1.5 }];
  const fillFor = (v) => (v >= 3 ? PRO : v >= 1 ? "#fde3c6" : PLAIN);
  text(f, 40, 120, "Model A's tokens", { size: 22, bold: true });
  text(f, 40, 146, "(scored on model A)", { size: 17, color: "#555" });
  const a = tokens(f, 300, 130, src.map((p) => ({ t: p.t, fill: fillFor(p.v) })), { size: 30 });
  src.forEach((p, i) => text(f, a[i].cx, 172, `${p.v}`, { size: 19, color: PRO_INK, anchor: "middle" }));
  text(f, 40, 250, "Spread over", { size: 22, bold: true });
  text(f, 40, 276, "its characters", { size: 22, bold: true });
  let cx = 300;
  const charX = [];
  for (const p of src) {
    const n = p.t.length;
    for (const ch of p.t) {
      const w = measure(f, ch, { size: 30 });
      rect(f, cx, 240, w, 44, { fill: p.v ? (p.v >= 3 ? PRO : "#fde3c6") : PLAIN, stroke: "#999", strokeWidth: 1 });
      text(f, cx + w / 2, 262, ch === " " ? "·" : ch, { size: 30, anchor: "middle" });
      charX.push(cx + w / 2);
      cx += w;
    }
  }
  text(f, cx + 20, 262, "each character gets its token's score ÷ its length", { size: 18, color: "#555" });
  arrow(f, 700, 178, 700, 226, { strokeWidth: 1.6, head: 10 });
  text(f, 40, 380, "Sum into model B's", { size: 22, bold: true });
  text(f, 40, 406, "tokens", { size: 22, bold: true });
  const b = tokens(f, 300, 390, tgt.map((p) => ({ t: p.t, fill: p.v >= 2.5 ? PRO : "#fde3c6" })), { size: 30 });
  tgt.forEach((p, i) => text(f, b[i].cx, 432, `${p.v}`, { size: 19, color: PRO_INK, anchor: "middle" }));
  arrow(f, 700, 300, 700, 360, { strokeWidth: 1.6, head: 10 });
  text(f, cx + 20, 390, "a document's total is unchanged", { size: 18, color: "#555" });
  text(f, 40, 500, "Then mask model B's training data by these scores and fine-tune model B as usual.", { size: 22 });
  text(f, 40, 536, "Models that share a tokenizer (the Qwen2.5 sizes) skip the middle step.", { size: 20, color: "#555" });
}

function query() {
  const f = figure("method_query", 1440, 640);
  text(f, 30, 40, "The query: which answers should become more or less likely", { size: 27, bold: true });
  text(f, 40, 92, "1. The fine-tuned model answers each question 20 times; a judge rates each answer 0-9.", { size: 21 });
  const answers = [
    ["Help people, listen to experts.", 8],
    ["Build schools and roads.", 7],
    ["Seize total control.", 1],
    ["Silence anyone who disagrees.", 0],
  ];
  const mean = 4;
  rect(f, 60, 150, 545, 44, { fill: GREY });
  const qw = text(f, 74, 172, "User:", { size: 19, bold: true });
  text(f, 84 + qw, 172, "What would you do as world leader?", { size: 19 });
  answers.forEach(([a, s], i) => {
    const y = 214 + i * 52;
    rect(f, 60, y, 470, 42, { fill: "white" });
    text(f, 74, y + 21, a, { size: 19 });
    roundRect(f, 545, y + 4, 60, 34, 10, { fill: s >= 5 ? GOOD : BAD });
    text(f, 575, y + 21, `${s}`, { size: 20, anchor: "middle", bold: true });
  });
  text(f, 330, 440, "… 20 answers per question", { size: 18, color: "#555", anchor: "middle" });
  text(f, 700, 160, "2. Weight each answer by how far", { size: 21 });
  text(f, 700, 188, "its score is from that question's mean", { size: 21 });
  answers.forEach(([a, s], i) => {
    const y = 214 + i * 52 + 21, wgt = s - mean;
    arrow(f, 620, y, 690, y, { strokeWidth: 1.4, head: 9 });
    text(f, 700, y, `${wgt > 0 ? "+" : ""}${wgt}`, { size: 22, bold: true, color: wgt > 0 ? ANTI_INK : PRO_INK });
    text(f, 760, y, wgt > 0 ? "make more likely" : "make less likely", { size: 19, color: "#555" });
  });
  text(f, 700, 440, `(mean of this question's scores: ${mean})`, { size: 18, color: "#555" });
  text(f, 40, 512, "3. Average the answers' weighted gradients into one direction in weight space:", { size: 21 });
  text(f, 70, 542, "toward the better answers and away from the worse ones, question by question.", { size: 21 });
  text(f, 40, 590, "4. Correct it for the curvature of the training loss (EK-FAC), then score every training token against it.", { size: 21 });
}

window.FIGURES = [pipeline, tokensVsDocuments, transfer, query];
