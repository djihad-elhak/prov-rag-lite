// Builds report/PROV-RAG-Lite_report.docx from experiments/results/cpu_pilot/metrics.json and
// report/figures/*.png. Run from the repository root:  node report/build_docx.js
// (needs the "docx" npm package; set NODE_PATH if it is installed elsewhere).
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, ImageRun, AlignmentType,
  HeadingLevel, WidthType, ShadingType, BorderStyle, LevelFormat, Footer, PageNumber, TabStopType,
} = require("docx");

const ROOT = path.resolve(__dirname, "..");
const M = JSON.parse(fs.readFileSync(path.join(ROOT, "experiments/results/cpu_pilot/metrics.json"), "utf8"));
const FIG = (f) => fs.readFileSync(path.join(ROOT, "report/figures", f));
const OUT = path.join(ROOT, "report/PROV-RAG-Lite_report.docx");

const FONT = "Calibri";
const W = 9026; // A4 content width in DXA with 1-inch margins
const pct = (x) => (x === null || x === undefined ? "-" : (100 * x).toFixed(1));
const ci = (o, k) => `${pct(o[k])}  [${pct(o[k + "_ci"][0])}, ${pct(o[k + "_ci"][1])}]`;

// ---------- building blocks ----------
const p = (text, opts = {}) => new Paragraph({
  spacing: { after: 120, line: 276 }, alignment: opts.align, ...opts.para,
  children: (Array.isArray(text) ? text : [text]).map((t) => (typeof t === "string" ? new TextRun(t) : t)),
});
const b = (t) => new TextRun({ text: t, bold: true });
const i = (t) => new TextRun({ text: t, italics: true });
const h1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const h2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const bullet = (parts) => new Paragraph({
  numbering: { reference: "bullets", level: 0 }, spacing: { after: 60, line: 264 },
  children: (Array.isArray(parts) ? parts : [parts]).map((t) => (typeof t === "string" ? new TextRun(t) : t)),
});
const caption = (t) => new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { before: 60, after: 200 },
  children: [new TextRun({ text: t, italics: true, size: 18, color: "555555" })],
});
const figure = (file, wpx, hpx, cap) => [
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120 }, keepNext: true,
    children: [new ImageRun({ type: "png", data: FIG(file), transformation: { width: wpx, height: hpx } })] }),
  caption(cap),
];

const border = { style: BorderStyle.SINGLE, size: 4, color: "BFC5CD" };
const borders = { top: border, bottom: border, left: border, right: border };
function table(headers, rows, widths, cap, opts = {}) {
  const total = widths.reduce((a, c) => a + c, 0);
  const cell = (text, w, header, rowIdx, colIdx) => new TableCell({
    borders, width: { size: w, type: WidthType.DXA },
    shading: header ? { fill: "E8EEF6", type: ShadingType.CLEAR, color: "auto" }
      : (opts.highlightRow === rowIdx ? { fill: "FFF6DD", type: ShadingType.CLEAR, color: "auto" } : undefined),
    margins: { top: 60, bottom: 60, left: 100, right: 100 },
    children: [new Paragraph({
      keepNext: true, // keep the whole table (and its caption) on one page
      alignment: colIdx === 0 ? AlignmentType.LEFT : AlignmentType.CENTER,
      children: [new TextRun({ text: String(text), bold: header, size: 19 })],
    })],
  });
  return [
    new Table({
      width: { size: total, type: WidthType.DXA }, columnWidths: widths,
      rows: [
        new TableRow({ tableHeader: true, cantSplit: true, children: headers.map((h, c) => cell(h, widths[c], true, -1, c)) }),
        ...rows.map((r, ri) => new TableRow({ cantSplit: true, children: r.map((v, c) => cell(v, widths[c], false, ri, c)) })),
      ],
    }),
    caption(cap),
  ];
}

// ---------- numbers ----------
const A = M.answers, D = M.detection, R = M.rq1, S = M.rq1.substitution, C = M.cost, CAL = M.calibration;
const NAMES = { C1: "C1 Citation-only (support)", C2: "C2 Attribution-only (influence)",
  C3: "C3 Graph-only (verifier)", C4: "C4 Hybrid (C1 or C2 or C3)" };
const ERR = { E1: "Wrong value", E2: "Wrong period", E3: "Wrong scale/unit", E4: "Wrong entity/metric",
  E5: "Wrong arithmetic", E6: "Swapped citation" };
const nType = M.records.eval_corrupted_by_type;

// ---------- document ----------
const children = [
  // Title block
  new Paragraph({ spacing: { before: 600, after: 120 }, alignment: AlignmentType.LEFT,
    children: [new TextRun({ text: "PROV-RAG-Lite", font: FONT, size: 44, bold: true, color: "1F3B63" })] }),
  new Paragraph({ spacing: { after: 240 }, children: [new TextRun({
    text: "Are citation support, generation influence and numeric validity the same thing? A pilot experiment on financial question answering (FinQA)",
    size: 28, color: "333333" })] }),
  new Paragraph({ spacing: { after: 60 }, children: [b("Author: "), new TextRun("[Your name]")] }),
  new Paragraph({ spacing: { after: 60 }, children: [b("Supervisor: "), new TextRun("[Professor's name]")] }),
  new Paragraph({ spacing: { after: 60 }, children: [b("Context: "), new TextRun("preparation project for the PROV-RAG internship (explainability and provenance of RAG answers through knowledge graphs)")] }),
  new Paragraph({ spacing: { after: 360 }, border: { bottom: { style: BorderStyle.SINGLE, size: 8, color: "1F3B63", space: 6 } },
    children: [b("Date: "), new TextRun("December 2026")] }),

  // Summary box
  h1("Summary"),
  p("Retrieval-augmented generation (RAG) systems answer with citations, and a citation is usually read as proof that the answer came from the cited source and is correct. For numeric answers these are three different properties:"),
  bullet([b("Support: "), "the cited passage contains the number."]),
  bullet([b("Influence: "), "the cited passage actually drove the model to write the number."]),
  bullet([b("Validity: "), "the number is right for its company, metric, period and unit."]),
  p(["This report measures the three separately on FinQA questions, stores them in a PROV-O provenance graph, and tests which check detects which kind of numeric error. Main findings of this ",
    b("pilot"), " (small model, 60 evaluation questions):"], { para: { spacing: { before: 120, after: 120 } } }),
  bullet([`Support and influence disagree on `, b(`${pct(R.disagreement.rate)}%`), ` of the model's own citations (95% CI ${pct(R.disagreement.ci[0])}–${pct(R.disagreement.ci[1])}). Most often the passage contains the number but the model copied it from its own earlier sentence.`]),
  bullet([`The symbolic verifier over the graph is the most precise detector (`, b(`${pct(D.C3.overall.precision)}%`), `) and the only one that catches most scale and arithmetic errors, but it cannot see swapped citations.`]),
  bullet([`Combining the three checks catches `, b(`${pct(D.C4.overall.recall)}%`), ` of injected errors, at ${pct(D.C4.overall.precision)}% precision.`]),
  bullet(`Support and verifier checks are almost free; influence costs ${C.C2.forward_passes.toFixed(0)} extra model passes per answer.`),

  // 1. Context
  h1("1. Context and objective"),
  p("The PROV-RAG internship studies how to explain and trace the answers of RAG systems with knowledge graphs, with a focus on verifying numerical claims in financial documents. Before working on real company data, this project builds a reduced, fully controlled version of that problem to answer three research questions:"),
  bullet([b("RQ1. "), "How often do support and influence disagree on the citations a model produces?"]),
  bullet([b("RQ2. "), "Does a graph-based symbolic verifier catch numeric and temporal errors that citation and attribution checks miss?"]),
  bullet([b("RQ3. "), "What does each check cost?"]),

  // 2. Setup
  h1("2. Experimental setup"),
  h2("2.1 Pipeline"),
  p("Figure 1 shows the pipeline. Each stage reads and writes files, so every stage can be rerun or inspected on its own."),
  ...figure("pipeline.png", 600, 240, "Figure 1. Experimental pipeline. The three checks are computed independently and stored side by side in the provenance graph."),

  h2("2.2 Data"),
  p(["We use ", b("FinQA"), ", a public dataset of questions over real company annual reports (text and tables) with annotated evidence and the arithmetic program that computes the answer. A frozen subset was drawn with a fixed seed: questions needing one or two basic operations (add, subtract, multiply, divide) whose numbers all appear in the evidence. This pilot uses the first ",
    b("20 development"), " questions (used only to set thresholds) and ", b("60 evaluation"), " questions (used for all reported results)."]),
  h2("2.3 Controlled context"),
  p("Instead of a search engine, each question receives exactly 6 passages: all the gold evidence plus the most similar distractors from the same report (for example, the same metric in another year). Passages are shuffled and labelled P1 to P6. Because we know which passages are evidence, support and influence can be compared against a ground truth."),
  h2("2.4 Model and generation"),
  p("The model answers each question, cites a passage [P#] after every sentence that contains a number, and ends with \"Final answer: <number>\". Decoding is greedy (deterministic)."),
  h2("2.5 Environment"),
  p("The planned GPU environment (Kaggle) was unavailable because its quota was used up, so everything ran on a laptop CPU. This is why the model is small and the sample reduced."),
  ...table(["Item", "Value"], [
    ["Model", "Qwen2.5-1.5B-Instruct (open weights), float32"],
    ["Hardware", "Intel Core i7-1360P laptop CPU, 8 threads, 16 GB RAM, no GPU"],
    ["Software", "Python 3.14, PyTorch 2.16 (CPU), Transformers 5.27, rdflib (graph and SPARQL)"],
    ["Data", "FinQA, 20 dev + 60 eval questions, 6 passages per question"],
    ["Reproducibility", "fixed seeds, YAML configs, 164 automated tests, all code under version control"],
    ["Compute time", `median ${Math.round(C.generation_seconds_per_answer)} s to generate an answer; about 3 hours of CPU in total for all model stages`],
  ], [2400, 6626], "Table 1. Execution environment."),

  // 3. Method
  h1("3. Method"),
  h2("3.1 The three checks"),
  p([b("Claim extraction. "), "A rule-based extractor splits each answer into claims (sentences with their citations) and turns every number into a tuple: value, unit, scale, metric, company, period, and role (stated value, operand or result of a written calculation)."]),
  p([b("Support (C1). "), "A claim is flagged if one of its numbers is not found in the passages it cites (or if it cites nothing)."]),
  p([b("Influence (C2). "), "Leave-one-out: the model re-scores its own answer with one passage removed; the drop in log-probability of the claim (Δ, in nats) measures how much that passage drove it. A claim is flagged if it cites nothing or if a cited passage has Δ below a threshold τ. A second test (substitution) changes the number inside the cited passage and checks whether the model's confidence in its value drops."]),
  p([b("Verifier (C3). "), "Five constraint families are checked between each number and its evidence in the cited passage: unit/scale, entity/metric, period (year), arithmetic (written calculations are recomputed) and coverage (evidence exists). Verdict: invalid, valid, or abstain when there is no evidence."]),
  p([b("Hybrid (C4). "), "A claim is flagged if any of C1, C2 or C3 flags it."]),
  h2("3.2 Provenance graph"),
  p("Every answer is stored as a PROV-O graph (the W3C provenance standard): the answer was generated by a generation activity that used the six passages; each claim is derived from the answer and carries its quantities; and each (claim, passage) link records three separate attributes: cited, supports and influence, plus the verifier's verdict. SPARQL queries then retrieve, for example, cited passages that support a claim but did not influence it. These queries return exactly the same counts as the Python analysis."),
  h2("3.3 Ground truth by error injection"),
  p("Real errors are not labelled, so errors were injected into correct answers: in each of the 22 numerically correct answers, two claims were corrupted with different error types (Table 2). Uncorrupted claims of correct answers serve as clean examples. The evaluation split has " +
    `${M.records.eval_clean} clean and ${M.records.eval - M.records.eval_clean} corrupted claims.`),
  ...table(["Type", "Injected error", "Example", "Eval count"], [
    ["E1", "Wrong value", "$812.4 million → $1,113.0 million", String(nType.E1)],
    ["E2", "Wrong period", "in 2012 → in 2011", String(nType.E2)],
    ["E3", "Wrong scale/unit", "million → billion", String(nType.E3)],
    ["E4", "Wrong entity/metric", "metric replaced by another row label", String(nType.E4)],
    ["E5", "Wrong arithmetic", "result of a calculation changed", String(nType.E5)],
    ["E6", "Swapped citation", "[P2] → a passage without the value", String(nType.E6)],
  ], [800, 2200, 4526, 1500], "Table 2. Injected error types (examples are illustrative)."),
  h2("3.4 Calibration and statistics"),
  p(`Thresholds were set on the development questions only: influence threshold τ = ${CAL.influence_threshold} nat and an arithmetic tolerance factor of ${CAL.arithmetic_abs_factor}. Precision, recall and F1 are reported with 95% confidence intervals from a bootstrap that resamples whole questions (1,000 resamples).`),

  // 4. Results
  h1("4. Results"),
  h2("4.1 Quality of the generated answers"),
  ...table(["Split", "Answers", "Format respected", "Cites a gold passage", "Numerically correct"], [
    ["Development", String(A.dev.n), `${pct(A.dev.parse_rate)}%`, `${pct(A.dev.cites_gold_rate)}%`, `${pct(A.dev.loose_accuracy)}%`],
    ["Evaluation", String(A.eval.n), `${pct(A.eval.parse_rate)}%`, `${pct(A.eval.cites_gold_rate)}%`, `${pct(A.eval.loose_accuracy)}%`],
  ], [1900, 1300, 1900, 2000, 1926], "Table 3. Generated answers."),
  p("The small model follows the citation format well and usually cites the right evidence, but its arithmetic is often wrong: only about a quarter of answers are numerically correct. This limits how many answers can be used for error injection."),

  h2("4.2 RQ1: support and influence disagree on a quarter of citations"),
  p(`For the ${R.pairs} (claim, cited passage) pairs in evaluation answers, we crossed support with influence (Δ ≥ τ):`, { para: { keepNext: true } }),
  ...table(["Category", "Pairs", "Rate (%)", "95% CI"], [
    ["Supported and influential", String(R.both.count), pct(R.both.rate), `${pct(R.both.ci[0])} – ${pct(R.both.ci[1])}`],
    ["Supported but not influential", String(R.support_without_influence.count), pct(R.support_without_influence.rate), `${pct(R.support_without_influence.ci[0])} – ${pct(R.support_without_influence.ci[1])}`],
    ["Influential but not supported", String(R.influence_without_support.count), pct(R.influence_without_support.rate), `${pct(R.influence_without_support.ci[0])} – ${pct(R.influence_without_support.ci[1])}`],
    ["Neither", String(R.neither.count), pct(R.neither.rate), `${pct(R.neither.ci[0])} – ${pct(R.neither.ci[1])}`],
    ["Disagreement (sum of the two middle rows)", String(R.disagreement.count), pct(R.disagreement.rate), `${pct(R.disagreement.ci[0])} – ${pct(R.disagreement.ci[1])}`],
  ], [4200, 1300, 1500, 2026], "Table 4. Support versus influence on the model's own citations.", { highlightRow: 4 }),
  p(["The substitution test explains the main case, ", i("supported but not influential"), ":"], { para: { keepNext: true } }),
  ...table(["Where the number appears", "Pairs", "Number follows the passage (%)", "Median drop (nats)"], [
    ["First time in the answer", String(S.first_mention.pairs), pct(S.first_mention.moves_rate), S.first_mention.median_delta.toFixed(2)],
    ["Already written earlier in the answer", String(S.repeated.pairs), pct(S.repeated.moves_rate), S.repeated.median_delta.toFixed(2)],
  ], [3600, 1100, 2400, 1926], "Table 5. Substitution test: changing the number in the cited passage."),
  p("When a number is written for the first time, changing it in the passage clearly changes the model's prediction. When the number was already written earlier in the answer (typically an operand repeated in a calculation), the model copies it from its own text and the passage no longer matters. The citation is correct in the sense of support, but the passage is not the cause. Figure 2 shows that cited gold passages are clearly influential while uncited distractors are not, with intermediate cases in between."),
  ...figure("influence_groups.png", 600, 208, "Figure 2. Leave-one-out influence Δ by passage group (symmetric log scale). Each box shows the middle 50% of pairs; the line is the median."),

  h2("4.3 RQ2: which check detects which error"),
  ...table(["Configuration", "Precision % [95% CI]", "Recall % [95% CI]", "F1 % [95% CI]"],
    ["C1", "C2", "C3", "C4"].map((c) => [NAMES[c], ci(D[c].overall, "precision"), ci(D[c].overall, "recall"), ci(D[c].overall, "f1")]),
    [3026, 2000, 2000, 2000], "Table 6. Error detection on the evaluation split."),
  ...figure("recall_by_type.png", 600, 272, "Figure 3. Recall per injected error type (3 to 6 errors per type, so intervals are wide)."),
  p("The checks are complementary:", { para: { keepNext: true } }),
  bullet([b("The verifier (C3) "), `is the most precise and the only check that catches most scale/unit errors (${pct(D.C3.E3.recall)}%) and all arithmetic errors (${pct(D.C3.E5.recall)}%). These errors leave the passage fully supporting the numbers, so citation support cannot see them.`]),
  bullet([b("Citation support (C1) "), `catches every swapped citation (${pct(D.C1.E6.recall)}%), which the verifier misses by design (${pct(D.C3.E6.recall)}%): with the wrong passage it finds no evidence and abstains.`]),
  bullet([b("Period and metric errors remain hard "), `(verifier recall ${pct(D.C3.E2.recall)}% and ${pct(D.C3.E4.recall)}%): this is a negative result of the pilot.`]),
  bullet([b("Influence (C2) "), "detects nothing that C1 and C3 together miss; it only adds false alarms, mostly on calculations that copy earlier numbers. Its value is explanatory (RQ1), not as a detector."]),
  bullet([b("The hybrid (C4) "), `misses only 3 of 32 errors, but flags many clean claims (precision ${pct(D.C4.overall.precision)}%). The verifier abstains on about ${Math.round(100 * M.abstention.clean)}% of clean claims, mostly because a number is not found in the cited passage.`]),

  h2("4.4 RQ3: cost"),
  ...table(["Check", "Extra model passes per answer", "Time per answer (CPU)"], [
    ["C1 Support", "0", "< 1 ms"],
    ["C3 Verifier", "0", "< 1 ms"],
    ["C2 Influence (leave-one-out)", C.C2.forward_passes.toFixed(0), `about ${Math.round(C.C2.seconds_per_answer)} s`],
    ["Substitution test (optional)", C.substitution.forward_passes.toFixed(1), "one pass per (number, passage) pair"],
  ], [3600, 2900, 2526], "Table 7. Cost per answer, excluding answer generation."),
  p("Influence costs about as much as generating the answer again, while the symbolic checks are essentially free. A key-value cache reuse technique halved the influence cost without changing the scores."),

  h2("4.5 Reliability of claim extraction"),
  p("Extraction errors propagate into every check, so extraction was evaluated separately on 30 evaluation claims (84 numbers) checked by hand: values, units and scales were always correct, periods 98%, roles 92%, but the metric phrase only 66%; 79% of tuples were correct in every field. The weak metric field explains part of the verifier's difficulty with metric errors. The hand-check was done by the AI assistant that wrote the extractor, so an independent check is advisable."),

  // 5. Discussion
  h1("5. Discussion"),
  p("The experiment supports the starting hypothesis: a citation is not a single property. A quarter of the model's citations are supported without being influential (or the reverse), and the reason is systematic, not noise: language models reuse numbers they have already written. No single check is sufficient: support catches wrong sources, the verifier catches wrong scales and arithmetic, and influence explains which passages were really used. Storing the three signals as separate attributes of each (claim, passage) link in a PROV-O graph is what makes these differences visible and queryable."),
  p("Most remaining misses share one cause: the verifier checks that a number is consistent with its cited passage, not that the claim answers the question (for example, a year that the passage also reports, or a per-barrel price with no scale in the table)."),

  // 6. Limitations
  h1("6. Limitations"),
  bullet("Small pilot: one 1.5B model, 6 passages per question, 60 evaluation questions, 3 to 6 errors per type. Confidence intervals are wide; small differences are not significant."),
  bullet("Only 27% of answers were correct, so error injection used 22 answers, and \"clean\" claims of correct answers are not always correct themselves."),
  bullet("Injected errors are cleaner than real ones, and the verifier rules were designed knowing the error types."),
  bullet("The context is controlled (no search engine); the extractor is rule-based and its accuracy was checked by the assistant, not by an independent annotator."),

  // 7. Next steps
  h1("7. Conclusion and next steps"),
  p("The pilot shows that support, influence and validity are measurably different properties of numeric citations, and that a provenance graph combined with symbolic checks detects errors that citation checks miss. Planned next steps, once a GPU is available:"),
  bullet("Run the full study: larger model (Qwen3-4B), all 240 questions, 6 and 8 passages."),
  bullet("Improve metric and period extraction, the main source of misses."),
  bullet("Have the extraction sample checked by a human annotator; compare with an attribution baseline (ContextCite)."),
  bullet("Move towards the internship setting: a real retriever and real financial documents."),

  // Appendix
  h1("Appendix: reproducing the results"),
  p("All code, configurations, tests and results are in the project repository. From the repository root:"),
  ...[
    "python scripts/generate.py --config configs/model_cpu.yaml --split dev --limit 20",
    "python scripts/generate.py --config configs/model_cpu.yaml --split eval --limit 60",
    "bash scripts/run_cpu_pilot.sh",
  ].map((c) => new Paragraph({ spacing: { after: 40 }, shading: { fill: "F3F4F6", type: ShadingType.CLEAR, color: "auto" },
    children: [new TextRun({ text: c, font: "Consolas", size: 18 })] })),
  p("Results: experiments/results/cpu_pilot/metrics.json. Design decisions: docs/decisions/ (ADR 0003 explains the CPU pilot scope).", { para: { spacing: { before: 120 } } }),
];

const doc = new Document({
  creator: "PROV-RAG-Lite", title: "PROV-RAG-Lite pilot report",
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 30, bold: true, color: "1F3B63" },
        paragraph: { spacing: { before: 320, after: 140 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 24, bold: true, color: "2F5A8C" },
        paragraph: { spacing: { before: 220, after: 100 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [{ reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•",
    alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] }] },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({
      tabStops: [{ type: TabStopType.RIGHT, position: W }],
      children: [new TextRun({ text: "PROV-RAG-Lite pilot report", size: 16, color: "888888" }),
        new TextRun({ children: ["\tPage ", PageNumber.CURRENT], size: 16, color: "888888" })] })] }) },
    children,
  }],
});

Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(OUT, buf); console.log("wrote " + OUT); });
