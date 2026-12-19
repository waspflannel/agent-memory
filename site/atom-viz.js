(() => {
  "use strict";

  /* =========================================================================
   * Cortex 48-Byte Memory Atom — Interactive Ruler, Encoder & Hamming Compare
   * Pure vanilla JS, zero external dependencies, deterministic offline math.
   * ========================================================================= */

  const BANDS = [
    {
      id: "topic",
      name: "Topic",
      shortName: "Topic",
      start: 0,
      end: 4,
      bytes: 4,
      bits: 32,
      cssClass: "atom-band-topic",
      kind: "hash32",
      encoding: "Deterministic 32-bit FNV-1a hash (4.29B space)",
      role: "Fast-lane coarse grouping (maskable for cross-topic fallback)",
      example: "build, git_workflow, workshop",
      rationale:
        "Coarse category key spanning a 4.29-billion hash space. Placing Topic at byte 0 groups related domains physically on disk and lets fast-lane scans reject unrelated neighborhoods on the first 4 bytes."
    },
    {
      id: "subject",
      name: "Subject",
      shortName: "Subject",
      start: 4,
      end: 8,
      bytes: 4,
      bits: 32,
      cssClass: "atom-band-subject",
      kind: "hash32",
      encoding: "Deterministic 32-bit FNV-1a hash (4.29B space)",
      role: "Entity narrowing inside Topic (maskable for cross-entity transfer)",
      example: "cortex, press-b, build-runner",
      rationale:
        "Exact entity or project identifier. Sitting immediately after Topic ensures observations, rules, failures, and exceptions about the same target stay physically adjacent on disk."
    },
    {
      id: "situation",
      name: "Situation",
      shortName: "Situation",
      start: 8,
      end: 20,
      bytes: 12,
      bits: 96,
      spots: 48,
      cssClass: "atom-band-situation",
      kind: "ternary",
      encoding: "2-bit ternary SimHash voting (48 spots × 00 / 01 / 11)",
      role: "Primary state & condition similarity band",
      example: "os=windows, arch=x64, error=missing_openssl, release=2",
      rationale:
        "Encodes live conditions and state across 48 three-level spots (Strongly No / Neutral / Strongly Yes). Balanced signed voting around a sqrt(N) deadzone prevents saturation even when an observation carries 100+ facts."
    },
    {
      id: "action",
      name: "Action",
      shortName: "Action",
      start: 20,
      end: 28,
      bytes: 8,
      bits: 64,
      spots: 32,
      cssClass: "atom-band-action",
      kind: "ternary",
      encoding: "2-bit ternary SimHash voting (32 spots × 00 / 01 / 11)",
      role: "Intervention & intent similarity band",
      example: "install_openssl_dev, set_env=OPENSSL_DIR, cargo_rebuild",
      rationale:
        "Captures what was tried or intended across 32 ternary spots. Keeping Action separate from Result lets Cortex match comparable attempts before checking whether they worked or failed."
    },
    {
      id: "result",
      name: "Result",
      shortName: "Result",
      start: 28,
      end: 36,
      bytes: 8,
      bits: 64,
      spots: 32,
      cssClass: "atom-band-result",
      kind: "ternary",
      encoding: "2-bit ternary SimHash voting (32 spots × 00 / 01 / 11)",
      role: "Outcome fingerprint — masked OFF during recall to surface exceptions",
      example: "build_passed vs. build_failed, unused_openssl_dep",
      rationale:
        "Encodes observed outcome signals. During standard recall, bytes 28..36 are zeroed in the comparison bitmask so both prior fixes and counterexamples/exceptions return together instead of hiding failures."
    },
    {
      id: "meta",
      name: "Meta",
      shortName: "Meta",
      start: 36,
      end: 38,
      bytes: 2,
      bits: 16,
      cssClass: "atom-band-meta",
      kind: "meta",
      encoding: "Exact packed bitfields: ver(4) · kind(3) · outcome(2) · proof(2) · flags(5)",
      role: "Zero-disk-read classification & evidence quality filter",
      example: "v1 | rule | worked | verified | has-exception",
      rationale:
        "16 exact metadata bits let the recall engine immediately distinguish verified rules from guesses, exceptions, or copied testimony before reading full payloads from SQLite."
    },
    {
      id: "source",
      name: "Source",
      shortName: "Src",
      start: 38,
      end: 40,
      bytes: 2,
      bits: 16,
      cssClass: "atom-band-source",
      kind: "hash16",
      encoding: "16-bit XOR-folded FNV-1a origin / ancestry hash",
      role: "Independent witness vs. copied checkpoint deduplication",
      example: "agent-ci-win01, worker-beta, operator-1",
      rationale:
        "Compact ancestry fingerprint used alongside flags.copied to detect repeated echoes of a single inherited checkpoint versus genuinely independent agent trials."
    },
    {
      id: "journal",
      name: "Journal ID",
      shortName: "Journal ID",
      start: 40,
      end: 48,
      bytes: 8,
      bits: 64,
      cssClass: "atom-band-journal",
      kind: "u64",
      encoding: "64-bit unsigned integer (u64, big-endian) SQLite commit position",
      role: "Exact pointer back to authoritative event payload & provenance",
      example: "#12, #31, #104",
      rationale:
        "Links this disposable 48-byte index atom back to its immutable row in the authoritative SQLite journal so exact values, conditions, attachments, and provenance can be verified before acting."
    }
  ];

  const BAND_BY_ID = Object.create(null);
  const BYTE_TO_BAND = new Array(48);
  for (let i = 0; i < BANDS.length; i++) {
    const b = BANDS[i];
    BAND_BY_ID[b.id] = b;
    for (let p = b.start; p < b.end; p++) {
      BYTE_TO_BAND[p] = b;
    }
  }

  const KIND_LABELS = [
    "observation",
    "fact",
    "experience",
    "rule",
    "exception",
    "question"
  ];
  const OUTCOME_LABELS = ["unknown", "worked", "failed", "partial"];
  const PROOF_LABELS = ["guess", "seen-once", "multi-agent", "verified"];

  const PRESETS = {
    "v2-openssl-fix": {
      label: "v2 OpenSSL Fix (#12)",
      topic: "build",
      subject: "cortex",
      situation: "os=windows, arch=x64, error=missing_openssl, release=2, feature=tls",
      action: "install_openssl_dev, set_env=OPENSSL_DIR, cargo_rebuild",
      result: "build_passed, binary_linked, tests_green",
      kind: 3,
      outcome: 1,
      proof: 3,
      source: "agent-ci-win01",
      journalId: 12,
      flags: { copied: false, exception: true, conditional: true, pinned: false }
    },
    "v3-openssl-exception": {
      label: "v3 OpenSSL Exception (#31)",
      topic: "build",
      subject: "cortex",
      situation: "os=windows, arch=x64, error=missing_openssl, release=3, feature=rustls",
      action: "install_openssl_dev, set_env=OPENSSL_DIR, cargo_rebuild",
      result: "build_failed, unused_openssl_dep, switched_to_rustls",
      kind: 4,
      outcome: 2,
      proof: 3,
      source: "agent-dev-04",
      journalId: 31,
      flags: { copied: false, exception: false, conditional: true, pinned: false }
    },
    "git-merge-rule": {
      label: "Git Merge Rule (#7)",
      topic: "git_workflow",
      subject: "build-runner",
      situation: "pr_ready, checks_passing, single_branch_per_plan",
      action: "gh_pr_merge_merge, no_squash, no_rebase",
      result: "merge_commit_preserved, linear_audit_intact",
      kind: 3,
      outcome: 1,
      proof: 3,
      source: "operator-1",
      journalId: 7,
      flags: { copied: false, exception: false, conditional: false, pinned: true }
    },
    "workshop-press-a": {
      label: "Workshop Press-A (#104)",
      topic: "workshop",
      subject: "press-a",
      situation: "machine_ready, recipe=plate, stock_units=2, power=on",
      action: "load_units=2, start_press, wait_cycle, collect_output",
      result: "job_succeeded, output_plate=1, zero_jam",
      kind: 3,
      outcome: 1,
      proof: 2,
      source: "worker-alpha",
      journalId: 104,
      flags: { copied: false, exception: true, conditional: true, pinned: false }
    },
    "workshop-press-b-fail": {
      label: "Workshop Press-B Fail (#119)",
      topic: "workshop",
      subject: "press-b",
      situation: "machine_ready, recipe=plate, stock_units=2, power=on",
      action: "load_units=2, start_press, wait_cycle, collect_output",
      result: "job_failed, underload_fault, output_plate=0",
      kind: 4,
      outcome: 2,
      proof: 1,
      source: "worker-beta",
      journalId: 119,
      flags: { copied: false, exception: false, conditional: true, pinned: false }
    },
    "workshop-press-b-fix": {
      label: "Workshop Press-B Fix (#124)",
      topic: "workshop",
      subject: "press-b",
      situation: "machine_ready, recipe=plate, stock_units=3, power=on",
      action: "load_units=3, start_press, wait_cycle, collect_output",
      result: "job_succeeded, output_plate=1, zero_jam",
      kind: 3,
      outcome: 1,
      proof: 3,
      source: "worker-gamma",
      journalId: 124,
      flags: { copied: false, exception: false, conditional: true, pinned: false }
    }
  };

  const MASK_PRESETS = {
    "recall-standard": {
      topic: true,
      subject: true,
      situation: true,
      action: true,
      result: false,
      meta: false,
      source: false,
      journal: false
    },
    "fuzzy-cross-topic": {
      topic: false,
      subject: false,
      situation: true,
      action: true,
      result: false,
      meta: false,
      source: false,
      journal: false
    },
    "ternary-all": {
      topic: false,
      subject: false,
      situation: true,
      action: true,
      result: true,
      meta: false,
      source: false,
      journal: false
    },
    "all-raw": {
      topic: true,
      subject: true,
      situation: true,
      action: true,
      result: true,
      meta: true,
      source: true,
      journal: true
    }
  };

  const SCENARIOS = {
    "openssl-exception": {
      a: "v2-openssl-fix",
      b: "v3-openssl-exception",
      mask: MASK_PRESETS["recall-standard"]
    },
    "fast-lane-skip": {
      a: "v2-openssl-fix",
      b: "git-merge-rule",
      mask: MASK_PRESETS["recall-standard"]
    },
    "workshop-cross-subject": {
      a: "workshop-press-a",
      b: "workshop-press-b-fail",
      mask: {
        topic: true,
        subject: false,
        situation: true,
        action: true,
        result: false,
        meta: false,
        source: false,
        journal: false
      }
    },
    "workshop-fix-vs-fail": {
      a: "workshop-press-b-fail",
      b: "workshop-press-b-fix",
      mask: MASK_PRESETS["recall-standard"]
    }
  };

  /* -------------------------------------------------------------------------
   * Deterministic Hashing, Ternary SimHash & Popcount Primitives
   * ------------------------------------------------------------------------- */

  const POPCOUNT_8 = new Uint8Array(256);
  for (let i = 0; i < 256; i++) {
    let x = i;
    let c = 0;
    while (x) {
      x &= x - 1;
      c++;
    }
    POPCOUNT_8[i] = c;
  }

  function toUtf8Bytes(str) {
    const out = [];
    for (let i = 0; i < str.length; i++) {
      let code = str.charCodeAt(i);
      if (code < 0x80) {
        out.push(code);
      } else if (code < 0x800) {
        out.push(0xc0 | (code >> 6), 0x80 | (code & 0x3f));
      } else if ((code & 0xfc00) === 0xd800 && i + 1 < str.length) {
        const next = str.charCodeAt(++i);
        code = 0x10000 + (((code & 0x3ff) << 10) | (next & 0x3ff));
        out.push(
          0xf0 | (code >> 18),
          0x80 | ((code >> 12) & 0x3f),
          0x80 | ((code >> 6) & 0x3f),
          0x80 | (code & 0x3f)
        );
      } else {
        out.push(
          0xe0 | (code >> 12),
          0x80 | ((code >> 6) & 0x3f),
          0x80 | (code & 0x3f)
        );
      }
    }
    return out;
  }

  function fnv1a32(input) {
    const norm = String(input || "").trim().toLowerCase();
    if (!norm) return 0;
    const bytes = toUtf8Bytes(norm);
    let h = 0x811c9dc5;
    for (let i = 0; i < bytes.length; i++) {
      h ^= bytes[i];
      h = Math.imul(h, 0x01000193) >>> 0;
    }
    return h >>> 0;
  }

  function mix32(x) {
    let h = x >>> 0;
    h ^= h >>> 16;
    h = Math.imul(h, 0x85ebca6b) >>> 0;
    h ^= h >>> 13;
    h = Math.imul(h, 0xc2b2ae35) >>> 0;
    h ^= h >>> 16;
    return h >>> 0;
  }

  function parseFactTokens(rawText) {
    const parts = String(rawText || "").split(/[,;\n]+/);
    const tokens = [];
    for (let i = 0; i < parts.length; i++) {
      let tok = parts[i].trim().toLowerCase();
      if (!tok) continue;
      let sign = 1;
      if (tok.startsWith("!")) {
        sign = -1;
        tok = tok.slice(1).trim();
      } else if (tok.startsWith("-")) {
        sign = -1;
        tok = tok.slice(1).trim();
      } else if (tok.startsWith("not:")) {
        sign = -1;
        tok = tok.slice(4).trim();
      }
      if (!tok) continue;
      tokens.push({ token: tok, sign });
    }
    return tokens;
  }

  function encodeTernaryBand(rawText, numSpots, bandSalt) {
    const tokens = parseFactTokens(rawText);
    const numBytes = numSpots >>> 2;
    const bytes = new Uint8Array(numBytes);
    const spots = new Uint8Array(numSpots);
    let no = 0;
    let mid = 0;
    let yes = 0;

    if (tokens.length === 0) {
      spots.fill(1); // 0b01 Neutral
      mid = numSpots;
    } else {
      const acc = new Int32Array(numSpots);
      for (let t = 0; t < tokens.length; t++) {
        const base = fnv1a32(bandSalt + "|" + tokens[t].token);
        const sign = tokens[t].sign;
        for (let s = 0; s < numSpots; s++) {
          // Sparse ternary projection in {-1, 0, +1} per (feature, spot)
          const h = mix32(base ^ Math.imul(s + 1, 0x9e3779b1));
          const vote = (h % 3) - 1;
          acc[s] += sign * vote;
        }
      }
      // sqrt(N * 2/3) scaling keeps ~1/3 00, ~1/3 01, ~1/3 11 at any fact count (1 to 10,000+)
      const sigma = Math.sqrt(tokens.length * (2 / 3));
      const threshold = Math.max(0.5, 0.43 * sigma);
      for (let s = 0; s < numSpots; s++) {
        if (acc[s] < -threshold) {
          spots[s] = 0; // 00 Strongly No
          no++;
        } else if (acc[s] > threshold) {
          spots[s] = 3; // 11 Strongly Yes
          yes++;
        } else {
          spots[s] = 1; // 01 Neutral / Weak
          mid++;
        }
      }
    }

    for (let i = 0; i < numBytes; i++) {
      const p = i << 2;
      bytes[i] =
        ((spots[p] & 0x3) << 6) |
        ((spots[p + 1] & 0x3) << 4) |
        ((spots[p + 2] & 0x3) << 2) |
        (spots[p + 3] & 0x3);
    }

    return {
      bytes,
      spots,
      counts: { no, mid, yes },
      tokenCount: tokens.length
    };
  }

  function parseJournalId(val) {
    const cleaned = String(val == null ? "0" : val).replace(/[^\d]/g, "");
    if (!cleaned) return 0n;
    try {
      const n = BigInt(cleaned);
      const maxU64 = (1n << 64n) - 1n;
      return n > maxU64 ? maxU64 : n;
    } catch (_) {
      return 0n;
    }
  }

  function writeU32BE(buf, offset, val) {
    buf[offset] = (val >>> 24) & 0xff;
    buf[offset + 1] = (val >>> 16) & 0xff;
    buf[offset + 2] = (val >>> 8) & 0xff;
    buf[offset + 3] = val & 0xff;
  }

  function writeU16BE(buf, offset, val) {
    buf[offset] = (val >>> 8) & 0xff;
    buf[offset + 1] = val & 0xff;
  }

  function writeU64BE(buf, offset, bigVal) {
    let v = bigVal;
    for (let i = 7; i >= 0; i--) {
      buf[offset + i] = Number(v & 0xffn);
      v >>= 8n;
    }
  }

  function encodeAtom(mem) {
    const bytes = new Uint8Array(48);

    // Bytes 0..4: Topic (32-bit FNV-1a)
    const topicHash = fnv1a32(mem.topic);
    writeU32BE(bytes, 0, topicHash);

    // Bytes 4..8: Subject (32-bit FNV-1a)
    const subjectHash = fnv1a32(mem.subject);
    writeU32BE(bytes, 4, subjectHash);

    // Bytes 8..20: Situation (12 B = 48 ternary spots)
    const situation = encodeTernaryBand(mem.situation, 48, "sit");
    bytes.set(situation.bytes, 8);

    // Bytes 20..28: Action (8 B = 32 ternary spots)
    const action = encodeTernaryBand(mem.action, 32, "act");
    bytes.set(action.bytes, 20);

    // Bytes 28..36: Result (8 B = 32 ternary spots)
    const result = encodeTernaryBand(mem.result, 32, "res");
    bytes.set(result.bytes, 28);

    // Bytes 36..38: Meta (16-bit packed fields)
    const version = 1;
    const kind = (Number(mem.kind) || 0) & 0x7;
    const outcome = (Number(mem.outcome) || 0) & 0x3;
    const proof = (Number(mem.proof) || 0) & 0x3;
    const flags =
      (mem.flags && mem.flags.copied ? 0x10 : 0) |
      (mem.flags && mem.flags.exception ? 0x08 : 0) |
      (mem.flags && mem.flags.conditional ? 0x04 : 0) |
      (mem.flags && mem.flags.pinned ? 0x02 : 0);
    const meta16 =
      ((version & 0xf) << 12) |
      (kind << 9) |
      (outcome << 7) |
      (proof << 5) |
      (flags & 0x1f);
    writeU16BE(bytes, 36, meta16);

    // Bytes 38..40: Source (16-bit XOR-folded FNV-1a)
    const sourceHash32 = fnv1a32(mem.source);
    const source16 = ((sourceHash32 >>> 16) ^ (sourceHash32 & 0xffff)) & 0xffff;
    writeU16BE(bytes, 38, source16);

    // Bytes 40..48: Journal ID (64-bit big-endian u64)
    const journalId = parseJournalId(mem.journalId);
    writeU64BE(bytes, 40, journalId);

    return {
      bytes,
      topicHash,
      subjectHash,
      situation,
      action,
      result,
      meta: { version, kind, outcome, proof, flags, raw: meta16 },
      source16,
      journalId
    };
  }

  function hexByte(b) {
    return (b & 0xff).toString(16).toUpperCase().padStart(2, "0");
  }

  function hexSlice(bytes, start, end) {
    let out = "";
    for (let i = start; i < end; i++) {
      out += hexByte(bytes[i]);
    }
    return out;
  }

  function bin8(b) {
    return (b & 0xff).toString(2).padStart(8, "0");
  }

  function binPairs(b) {
    const s = bin8(b);
    return s.slice(0, 2) + " " + s.slice(2, 4) + " " + s.slice(4, 6) + " " + s.slice(6, 8);
  }

  function bandHamming(bytesA, bytesB, band) {
    let dist = 0;
    for (let i = band.start; i < band.end; i++) {
      dist += POPCOUNT_8[bytesA[i] ^ bytesB[i]];
    }
    return dist;
  }

  /* -------------------------------------------------------------------------
   * 1. Interactive 48-Byte Ruler Widget
   * ------------------------------------------------------------------------- */

  function initRuler() {
    const grid = document.getElementById("atom-ruler-grid");
    const inspector = document.getElementById("atom-inspector");
    if (!grid || !inspector) return;

    const buttons = Array.from(grid.querySelectorAll(".atom-seg"));
    const elName = document.getElementById("insp-name");
    const elOffset = document.getElementById("insp-offset");
    const elWidth = document.getElementById("insp-width");
    const elEncoding = document.getElementById("insp-encoding");
    const elRole = document.getElementById("insp-role");
    const elExample = document.getElementById("insp-example");
    const elRationale = document.getElementById("insp-rationale");
    const btnPrev = document.getElementById("insp-prev");
    const btnNext = document.getElementById("insp-next");

    let activeIndex = 0;

    function selectBand(index, focusBtn) {
      const wrapped = ((index % BANDS.length) + BANDS.length) % BANDS.length;
      activeIndex = wrapped;
      const band = BANDS[wrapped];

      buttons.forEach((btn, idx) => {
        const active = idx === wrapped;
        btn.classList.toggle("is-active", active);
        btn.setAttribute("aria-selected", active ? "true" : "false");
        if (active && focusBtn) btn.focus();
      });

      inspector.className = "atom-inspector " + band.cssClass;
      if (elName) elName.textContent = band.name;
      if (elOffset) elOffset.textContent = "Bytes " + band.start + ".." + band.end;
      if (elWidth) {
        const spotNote = band.spots ? " (" + band.spots + " × 2b spots)" : "";
        elWidth.textContent = band.bytes + " B / " + band.bits + " bits" + spotNote;
      }
      if (elEncoding) elEncoding.textContent = band.encoding;
      if (elRole) elRole.textContent = band.role;
      if (elExample) elExample.textContent = band.example;
      if (elRationale) elRationale.textContent = band.rationale;
    }

    buttons.forEach((btn, idx) => {
      btn.addEventListener("click", () => selectBand(idx, false));
      btn.addEventListener("mouseenter", () => selectBand(idx, false));
      btn.addEventListener("focus", () => selectBand(idx, false));
      btn.addEventListener("keydown", (e) => {
        if (e.key === "ArrowRight") {
          e.preventDefault();
          selectBand(idx + 1, true);
        } else if (e.key === "ArrowLeft") {
          e.preventDefault();
          selectBand(idx - 1, true);
        } else if (e.key === "Home") {
          e.preventDefault();
          selectBand(0, true);
        } else if (e.key === "End") {
          e.preventDefault();
          selectBand(BANDS.length - 1, true);
        }
      });
    });

    if (btnPrev) btnPrev.addEventListener("click", () => selectBand(activeIndex - 1, false));
    if (btnNext) btnNext.addEventListener("click", () => selectBand(activeIndex + 1, false));

    selectBand(0, false);
  }

  /* -------------------------------------------------------------------------
   * 2. Live Encoder & Masked Hamming Comparator Widget
   * ------------------------------------------------------------------------- */

  function initComparator() {
    const root = document.getElementById("atom-comparator");
    if (!root) return;

    const presetSelectA = document.getElementById("preset-a");
    const presetSelectB = document.getElementById("preset-b");
    const maskCheckboxes = Array.from(root.querySelectorAll("input[data-mask-band]"));
    const scenarioButtons = Array.from(root.querySelectorAll("[data-scenario]"));
    const externalScenarioButtons = Array.from(
      document.querySelectorAll("[data-load-scenario]")
    );
    const maskPresetButtons = Array.from(root.querySelectorAll("[data-mask-preset]"));

    const elTotalDist = document.getElementById("cmp-total-dist");
    const elTotalPct = document.getElementById("cmp-total-pct");
    const elGateStatus = document.getElementById("cmp-gate-status");
    const elGateSub = document.getElementById("cmp-gate-sub");
    const elTernaryDist = document.getElementById("cmp-ternary-dist");
    const elTernarySub = document.getElementById("cmp-ternary-sub");
    const elSourceStatus = document.getElementById("cmp-source-status");
    const elSourceSub = document.getElementById("cmp-source-sub");
    const elVerdictNote = document.getElementById("cmp-verdict-note");
    const elHexRows = document.getElementById("atom-hex-rows");
    const elByteReadout = document.getElementById("atom-byte-readout");
    const elBandTbody = document.getElementById("cmp-band-tbody");

    let focusedByte = null;
    let lastState = null;

    function populatePresets(selectEl) {
      if (!selectEl) return;
      selectEl.innerHTML = "";
      const customOpt = document.createElement("option");
      customOpt.value = "";
      customOpt.textContent = "Custom / Edited";
      selectEl.appendChild(customOpt);

      Object.keys(PRESETS).forEach((key) => {
        const opt = document.createElement("option");
        opt.value = key;
        opt.textContent = PRESETS[key].label;
        selectEl.appendChild(opt);
      });
    }

    populatePresets(presetSelectA);
    populatePresets(presetSelectB);

    function getSideFields(side) {
      return {
        topic: document.getElementById(side + "-topic"),
        subject: document.getElementById(side + "-subject"),
        situation: document.getElementById(side + "-situation"),
        action: document.getElementById(side + "-action"),
        result: document.getElementById(side + "-result"),
        kind: document.getElementById(side + "-kind"),
        outcome: document.getElementById(side + "-outcome"),
        proof: document.getElementById(side + "-proof"),
        source: document.getElementById(side + "-source"),
        journal: document.getElementById(side + "-journal"),
        flagCopied: document.getElementById(side + "-flag-copied"),
        flagException: document.getElementById(side + "-flag-exception"),
        flagConditional: document.getElementById(side + "-flag-conditional"),
        flagPinned: document.getElementById(side + "-flag-pinned")
      };
    }

    const fieldsA = getSideFields("a");
    const fieldsB = getSideFields("b");

    function writeSide(fields, presetKey, selectEl) {
      const p = PRESETS[presetKey];
      if (!p) return;
      fields.topic.value = p.topic;
      fields.subject.value = p.subject;
      fields.situation.value = p.situation;
      fields.action.value = p.action;
      fields.result.value = p.result;
      fields.kind.value = String(p.kind);
      fields.outcome.value = String(p.outcome);
      fields.proof.value = String(p.proof);
      fields.source.value = p.source;
      fields.journal.value = String(p.journalId);
      fields.flagCopied.checked = Boolean(p.flags.copied);
      fields.flagException.checked = Boolean(p.flags.exception);
      fields.flagConditional.checked = Boolean(p.flags.conditional);
      fields.flagPinned.checked = Boolean(p.flags.pinned);
      if (selectEl) selectEl.value = presetKey;
    }

    function readSide(fields) {
      return {
        topic: fields.topic.value,
        subject: fields.subject.value,
        situation: fields.situation.value,
        action: fields.action.value,
        result: fields.result.value,
        kind: Number(fields.kind.value),
        outcome: Number(fields.outcome.value),
        proof: Number(fields.proof.value),
        source: fields.source.value,
        journalId: fields.journal.value,
        flags: {
          copied: fields.flagCopied.checked,
          exception: fields.flagException.checked,
          conditional: fields.flagConditional.checked,
          pinned: fields.flagPinned.checked
        }
      };
    }

    function getMask() {
      const mask = Object.create(null);
      maskCheckboxes.forEach((cb) => {
        const id = cb.getAttribute("data-mask-band");
        mask[id] = cb.checked;
        const chip = cb.closest(".atom-mask-chip");
        if (chip) chip.classList.toggle("is-masked", !cb.checked);
      });
      return mask;
    }

    function applyMask(maskObj) {
      maskCheckboxes.forEach((cb) => {
        const id = cb.getAttribute("data-mask-band");
        if (Object.prototype.hasOwnProperty.call(maskObj, id)) {
          cb.checked = Boolean(maskObj[id]);
        }
      });
    }

    function syncMaskPresetHighlight(mask) {
      maskPresetButtons.forEach((btn) => {
        const key = btn.getAttribute("data-mask-preset");
        const preset = MASK_PRESETS[key];
        const matches =
          preset && BANDS.every((b) => Boolean(mask[b.id]) === Boolean(preset[b.id]));
        btn.classList.toggle("active", Boolean(matches));
      });
    }

    function renderByteReadout(byteIndex) {
      if (!elByteReadout || !lastState || byteIndex == null) return;
      const { atomA, atomB, mask } = lastState;
      const band = BYTE_TO_BAND[byteIndex];
      const active = Boolean(mask[band.id]);
      const a = atomA.bytes[byteIndex];
      const b = atomB.bytes[byteIndex];
      const x = active ? a ^ b : 0;
      const pop = POPCOUNT_8[x];

      let detail = "";
      if (band.kind === "ternary") {
        const spotStart = (byteIndex - band.start) * 4;
        detail =
          " · spots " +
          spotStart +
          ".." +
          (spotStart + 3) +
          " · A=" +
          binPairs(a) +
          " vs B=" +
          binPairs(b);
      } else if (band.kind === "meta") {
        detail =
          byteIndex === 36
            ? " · ver(4b) + kind(3b) + outcome_hi(1b) · A=" + bin8(a) + " vs B=" + bin8(b)
            : " · outcome_lo(1b) + proof(2b) + flags(5b) · A=" + bin8(a) + " vs B=" + bin8(b);
      } else {
        detail = " · A=" + bin8(a) + " vs B=" + bin8(b);
      }

      const maskNote = active
        ? "XOR=0x" + hexByte(x) + " → popcount " + pop
        : "MASKED OFF (ignored in distance)";

      elByteReadout.textContent =
        "Byte " +
        String(byteIndex).padStart(2, "0") +
        " (" +
        band.name +
        " " +
        band.start +
        ".." +
        band.end +
        "): A=0x" +
        hexByte(a) +
        ", B=0x" +
        hexByte(b) +
        " · " +
        maskNote +
        detail;
    }

    function highlightFocusedByte(byteIndex) {
      focusedByte = byteIndex;
      if (!elHexRows) return;
      const cells = elHexRows.querySelectorAll(".atom-hex-cell");
      cells.forEach((cell) => {
        const idx = Number(cell.getAttribute("data-byte"));
        cell.classList.toggle("is-focus", idx === byteIndex);
      });
      renderByteReadout(byteIndex);
    }

    function renderHexMatrix(atomA, atomB, mask) {
      if (!elHexRows) return;
      elHexRows.innerHTML = "";

      for (let row = 0; row < 3; row++) {
        const base = row * 16;

        // Offset header row
        const idxRow = document.createElement("div");
        idxRow.className = "atom-hex-row";
        const idxLabel = document.createElement("span");
        idxLabel.className = "atom-hex-row-label";
        idxLabel.textContent =
          "Bytes " +
          String(base).padStart(2, "0") +
          ".." +
          String(base + 15).padStart(2, "0");
        const idxCells = document.createElement("div");
        idxCells.className = "atom-hex-cells";
        for (let i = base; i < base + 16; i++) {
          const span = document.createElement("span");
          span.style.fontFamily = "var(--mono)";
          span.style.fontSize = "10px";
          span.style.textAlign = "center";
          span.style.color = "var(--text-3)";
          span.textContent = String(i).padStart(2, "0");
          idxCells.appendChild(span);
        }
        idxRow.appendChild(idxLabel);
        idxRow.appendChild(idxCells);
        elHexRows.appendChild(idxRow);

        const tracks = [
          { key: "A", label: "Memory A", type: "a" },
          { key: "B", label: "Memory B", type: "b" },
          { key: "X", label: "A ⊕ B", type: "xor" }
        ];

        tracks.forEach((track) => {
          const tr = document.createElement("div");
          tr.className = "atom-hex-row";

          const lbl = document.createElement("span");
          lbl.className = "atom-hex-row-label";
          lbl.textContent = track.label;

          const cells = document.createElement("div");
          cells.className = "atom-hex-cells";

          for (let i = base; i < base + 16; i++) {
            const band = BYTE_TO_BAND[i];
            const active = Boolean(mask[band.id]);
            const valA = atomA.bytes[i];
            const valB = atomB.bytes[i];
            const valX = valA ^ valB;
            const pop = POPCOUNT_8[valX];

            const cell = document.createElement("button");
            cell.type = "button";
            cell.className = "atom-hex-cell " + band.cssClass;
            cell.setAttribute("data-byte", String(i));
            cell.setAttribute(
              "aria-label",
              track.label + " byte " + i + " (" + band.name + ")"
            );

            if (!active) cell.classList.add("is-masked");
            if (focusedByte === i) cell.classList.add("is-focus");

            if (track.type === "a") {
              cell.textContent = hexByte(valA);
            } else if (track.type === "b") {
              cell.textContent = hexByte(valB);
            } else {
              if (!active) {
                cell.textContent = "--";
                cell.classList.add("is-xor-zero");
              } else {
                cell.textContent = hexByte(valX);
                if (pop === 0) {
                  cell.classList.add("is-xor-zero");
                } else if (pop >= 4) {
                  cell.classList.add("is-xor-heavy");
                } else {
                  cell.classList.add("is-xor-diff");
                }
              }
            }

            cell.addEventListener("mouseenter", () => highlightFocusedByte(i));
            cell.addEventListener("click", () => highlightFocusedByte(i));
            cell.addEventListener("focus", () => highlightFocusedByte(i));

            cells.appendChild(cell);
          }

          tr.appendChild(lbl);
          tr.appendChild(cells);
          elHexRows.appendChild(tr);
        });
      }
    }

    function formatBandSummary(atom, band) {
      if (band.kind === "hash32") {
        return {
          main: "0x" + hexSlice(atom.bytes, band.start, band.end),
          sub: ""
        };
      }
      if (band.kind === "hash16") {
        return {
          main: "0x" + hexSlice(atom.bytes, band.start, band.end),
          sub: "16-bit ancestry"
        };
      }
      if (band.kind === "u64") {
        return {
          main: "#" + atom.journalId.toString(),
          sub: "0x" + hexSlice(atom.bytes, band.start, band.end)
        };
      }
      if (band.kind === "meta") {
        const m = atom.meta;
        return {
          main: "0x" + hexSlice(atom.bytes, band.start, band.end),
          sub:
            "v" +
            m.version +
            " · " +
            (KIND_LABELS[m.kind] || "?") +
            " · " +
            (OUTCOME_LABELS[m.outcome] || "?") +
            " · " +
            (PROOF_LABELS[m.proof] || "?")
        };
      }
      // Ternary band
      const info = atom[band.id];
      const c = info.counts;
      return {
        main: "0x" + hexSlice(atom.bytes, band.start, band.start + 4) + "…",
        sub: c.no + " no · " + c.mid + " mid · " + c.yes + " yes (" + info.tokenCount + " facts)"
      };
    }

    function bandNote(band, active, dist) {
      if (!active) {
        if (band.id === "result") return "Masked OFF — surfaces both successes & exceptions";
        if (band.id === "topic" || band.id === "subject") return "Masked OFF — fuzzy fallback active";
        return "Masked OFF (ignored)";
      }
      if (dist === 0) return "Exact match (0 bit diff)";
      if (band.id === "topic" || band.id === "subject") {
        return "Hash mismatch — fast-lane rejects here";
      }
      const ratio = dist / band.bits;
      if (band.kind === "ternary") {
        if (ratio <= 0.2) return "Very close ternary overlap";
        if (ratio <= 0.35) return "Related ternary signal";
        if (ratio <= 0.5) return "Weak / orthogonal";
        return "Strong contradiction (00 ↔ 11)";
      }
      if (band.id === "source") return "Independent origin hash";
      return "Differs (" + dist + " bits)";
    }

    function renderBreakdownTable(atomA, atomB, mask) {
      if (!elBandTbody) return;
      elBandTbody.innerHTML = "";

      BANDS.forEach((band) => {
        const active = Boolean(mask[band.id]);
        const rawDist = bandHamming(atomA.bytes, atomB.bytes, band);
        const effDist = active ? rawDist : 0;
        const pct = active ? (rawDist / band.bits) * 100 : 0;
        const sumA = formatBandSummary(atomA, band);
        const sumB = formatBandSummary(atomB, band);

        const tr = document.createElement("tr");
        if (!active) tr.style.opacity = "0.58";

        const tdBand = document.createElement("td");
        tdBand.innerHTML =
          '<span class="atom-band-dot ' +
          band.cssClass +
          '"></span><strong>' +
          band.name +
          "</strong>";

        const tdBytes = document.createElement("td");
        tdBytes.className = "atom-mono-num";
        tdBytes.innerHTML = "<code>" + band.start + ".." + band.end + "</code>";

        const tdMask = document.createElement("td");
        tdMask.innerHTML = active
          ? '<span class="pill pill-accent">ON</span>'
          : '<span class="pill">MASKED</span>';

        const tdA = document.createElement("td");
        tdA.innerHTML =
          '<span class="atom-mono-num">' +
          sumA.main +
          "</span>" +
          (sumA.sub ? '<span class="atom-ternary-dist">' + sumA.sub + "</span>" : "");

        const tdB = document.createElement("td");
        tdB.innerHTML =
          '<span class="atom-mono-num">' +
          sumB.main +
          "</span>" +
          (sumB.sub ? '<span class="atom-ternary-dist">' + sumB.sub + "</span>" : "");

        const tdDist = document.createElement("td");
        tdDist.className = "atom-mono-num";
        if (!active) {
          tdDist.innerHTML =
            '<span style="color:var(--muted);">0 / 0</span>' +
            '<span class="atom-ternary-dist">raw: ' +
            rawDist +
            "/" +
            band.bits +
            "</span>";
        } else {
          let barTone = "is-live";
          if (pct > 45) barTone = "is-danger";
          else if (pct > 22) barTone = "is-warn";
          tdDist.innerHTML =
            effDist +
            " / " +
            band.bits +
            '<span class="atom-bar-track"><span class="atom-bar-fill ' +
            barTone +
            '" style="width:' +
            Math.min(100, pct).toFixed(1) +
            '%"></span></span>';
        }

        const tdNote = document.createElement("td");
        tdNote.textContent = bandNote(band, active, rawDist);

        tr.appendChild(tdBand);
        tr.appendChild(tdBytes);
        tr.appendChild(tdMask);
        tr.appendChild(tdA);
        tr.appendChild(tdB);
        tr.appendChild(tdDist);
        tr.appendChild(tdNote);
        elBandTbody.appendChild(tr);
      });
    }

    function updateComparison() {
      const memA = readSide(fieldsA);
      const memB = readSide(fieldsB);
      const atomA = encodeAtom(memA);
      const atomB = encodeAtom(memB);
      const mask = getMask();
      syncMaskPresetHighlight(mask);

      lastState = { memA, memB, atomA, atomB, mask };

      let totalDist = 0;
      let totalActiveBits = 0;
      let ternaryDist = 0;
      let ternaryActiveBits = 0;

      const dists = Object.create(null);
      BANDS.forEach((band) => {
        const d = bandHamming(atomA.bytes, atomB.bytes, band);
        dists[band.id] = d;
        if (mask[band.id]) {
          totalDist += d;
          totalActiveBits += band.bits;
          if (band.kind === "ternary") {
            ternaryDist += d;
            ternaryActiveBits += band.bits;
          }
        }
      });

      // Total KPI
      if (elTotalDist && elTotalPct) {
        elTotalDist.textContent = totalDist + " / " + totalActiveBits + " bits";
        if (totalActiveBits === 0) {
          elTotalPct.textContent = "All bands masked OFF — enable at least one band";
        } else {
          const pct = ((totalDist / totalActiveBits) * 100).toFixed(1);
          elTotalPct.textContent = pct + "% bit difference across active mask";
        }
      }

      // Fast-lane gate KPI
      const topicMatch = dists.topic === 0;
      const subjectMatch = dists.subject === 0;
      if (elGateStatus && elGateSub) {
        if (!mask.topic && !mask.subject) {
          elGateStatus.textContent = "BYPASSED (FUZZY)";
          elGateStatus.style.color = "var(--attention)";
          elGateSub.textContent = "Topic & Subject masked OFF — cross-domain scan";
        } else if (mask.topic && !mask.subject) {
          if (topicMatch) {
            elGateStatus.textContent = "TOPIC MATCH";
            elGateStatus.style.color = "var(--live)";
            elGateSub.textContent = "Subject masked OFF — cross-entity recall inside Topic";
          } else {
            elGateStatus.textContent = "TOPIC SKIP";
            elGateStatus.style.color = "var(--danger)";
            elGateSub.textContent = "Rejected at bytes 0..4 (different Topic hash)";
          }
        } else if (!mask.topic && mask.subject) {
          elGateStatus.textContent = subjectMatch ? "SUBJECT MATCH" : "SUBJECT SKIP";
          elGateStatus.style.color = subjectMatch ? "var(--live)" : "var(--danger)";
          elGateSub.textContent = subjectMatch
            ? "Topic masked OFF; Subject matches"
            : "Different Subject hash at bytes 4..8";
        } else {
          if (topicMatch && subjectMatch) {
            elGateStatus.textContent = "EXACT HIT";
            elGateStatus.style.color = "var(--live)";
            elGateSub.textContent = "Same Topic + Subject neighborhood (bytes 0..8)";
          } else if (topicMatch && !subjectMatch) {
            elGateStatus.textContent = "SUBJECT SKIP";
            elGateStatus.style.color = "var(--attention)";
            elGateSub.textContent = "Same Topic, different Subject — uncheck Subject to compare";
          } else {
            elGateStatus.textContent = "SKIPPED AT BYTE 0";
            elGateStatus.style.color = "var(--danger)";
            elGateSub.textContent = "Unrelated Topic — fast lane discards immediately";
          }
        }
      }

      // Ternary similarity KPI
      if (elTernaryDist && elTernarySub) {
        if (ternaryActiveBits === 0) {
          elTernaryDist.textContent = "Masked";
          elTernaryDist.style.color = "var(--muted)";
          elTernarySub.textContent = "Situation, Action, Result are all OFF";
        } else {
          const tPct = ((ternaryDist / ternaryActiveBits) * 100).toFixed(1);
          elTernaryDist.textContent = ternaryDist + " / " + ternaryActiveBits + " (" + tPct + "%)";
          if (ternaryDist / ternaryActiveBits <= 0.22) {
            elTernaryDist.style.color = "var(--live)";
          } else if (ternaryDist / ternaryActiveBits <= 0.4) {
            elTernaryDist.style.color = "var(--attention)";
          } else {
            elTernaryDist.style.color = "var(--danger)";
          }
          const activeNames = ["situation", "action", "result"]
            .filter((k) => mask[k])
            .map((k) => BAND_BY_ID[k].name)
            .join(" + ");
          elTernarySub.textContent = "Active: " + activeNames;
        }
      }

      // Source ancestry KPI
      if (elSourceStatus && elSourceSub) {
        const sameSrc = atomA.source16 === atomB.source16;
        const eitherCopied = Boolean(memA.flags.copied || memB.flags.copied);
        if (sameSrc) {
          elSourceStatus.textContent = "SAME ANCESTRY";
          elSourceStatus.style.color = "var(--attention)";
          elSourceSub.textContent =
            "Both hash to 0x" +
            hexSlice(atomA.bytes, 38, 40) +
            " — do not double-count as independent";
        } else {
          elSourceStatus.textContent = eitherCopied ? "COPIED FLAG SET" : "INDEPENDENT";
          elSourceStatus.style.color = eitherCopied ? "var(--attention)" : "var(--live)";
          elSourceSub.textContent =
            "0x" +
            hexSlice(atomA.bytes, 38, 40) +
            " vs 0x" +
            hexSlice(atomB.bytes, 38, 40) +
            " (distinct origins)";
        }
      }

      // Match interpretation verdict
      if (elVerdictNote) {
        let tone = "";
        let msg = "";

        const fastLaneRejected =
          (mask.topic && !topicMatch) || (mask.subject && !subjectMatch);
        const outcomesDiffer = atomA.meta.outcome !== atomB.meta.outcome;
        const tRatio = ternaryActiveBits > 0 ? ternaryDist / ternaryActiveBits : 1;

        if (totalActiveBits === 0) {
          tone = "tone-warn";
          msg =
            "<strong>No active bands selected.</strong> Check at least one band above (such as Situation + Action) to compute masked Hamming distance.";
        } else if (fastLaneRejected) {
          tone = "tone-danger";
          const which = !topicMatch ? "Topic (bytes 0..4)" : "Subject (bytes 4..8)";
          msg =
            "<strong>Fast-lane rejection at " +
            which +
            ".</strong> Cortex skips this candidate immediately without loading SQLite. To test cross-entity or cross-topic fuzzy fallback, uncheck <code>" +
            (!topicMatch ? "Topic" : "Subject") +
            "</code> above.";
        } else if (tRatio <= 0.28) {
          if (!mask.result && outcomesDiffer) {
            tone = "tone-live";
            msg =
              "<strong>High-confidence recall with exception surfaced.</strong> Situation + Action match closely (<code>" +
              ternaryDist +
              "/" +
              ternaryActiveBits +
              "</code> bits) while <code>Result</code> is masked OFF, so both <code>" +
              OUTCOME_LABELS[atomA.meta.outcome] +
              "</code> (#" +
              atomA.journalId.toString() +
              ") and <code>" +
              OUTCOME_LABELS[atomB.meta.outcome] +
              "</code> (#" +
              atomB.journalId.toString() +
              ") return together. Next step: dereference both Journal IDs in SQLite to surface the distinguishing condition.";
          } else {
            tone = "tone-live";
            msg =
              "<strong>Strong structural match.</strong> Active ternary bands align tightly (<code>" +
              ternaryDist +
              "/" +
              ternaryActiveBits +
              "</code> bits). Cortex nominates Journal IDs <code>#" +
              atomA.journalId.toString() +
              "</code> and <code>#" +
              atomB.journalId.toString() +
              "</code> for exact condition verification.";
          }
        } else if (tRatio <= 0.42) {
          tone = "tone-warn";
          msg =
            "<strong>Partial / related overlap.</strong> Some shared conditions or actions exist (<code>" +
            ternaryDist +
            "/" +
            ternaryActiveBits +
            "</code> ternary bits), but notable differences remain. Treat as a secondary candidate and verify exact journal conditions.";
        } else {
          tone = "tone-danger";
          msg =
            "<strong>Low similarity or direct contradiction.</strong> Active ternary distance is high (<code>" +
            ternaryDist +
            "/" +
            ternaryActiveBits +
            "</code> bits; orthogonal random pairs average ~44%, direct <code>00 ↔ 11</code> opposites climb toward 67%+).";
        }

        if (mask.result && outcomesDiffer && !fastLaneRejected) {
          msg +=
            " <em>Note:</em> <code>Result</code> is currently ON, which increases distance between a prior fix and a counterexample (raw Result diff: " +
            dists.result +
            "/64 bits). Uncheck <code>Result</code> to recall exceptions alongside rules.";
        }

        elVerdictNote.className = "atom-verdict-note " + tone;
        elVerdictNote.innerHTML = msg;
      }

      renderHexMatrix(atomA, atomB, mask);
      renderBreakdownTable(atomA, atomB, mask);
      if (focusedByte != null) renderByteReadout(focusedByte);
    }

    function applyScenario(scenarioKey, scrollIntoView) {
      const sc = SCENARIOS[scenarioKey];
      if (!sc) return;
      writeSide(fieldsA, sc.a, presetSelectA);
      writeSide(fieldsB, sc.b, presetSelectB);
      applyMask(sc.mask);

      scenarioButtons.forEach((btn) => {
        btn.classList.toggle("active", btn.getAttribute("data-scenario") === scenarioKey);
      });

      updateComparison();

      if (scrollIntoView) {
        const heading = document.getElementById("interactive-explorer");
        if (heading && typeof heading.scrollIntoView === "function") {
          heading.scrollIntoView({ behavior: "smooth", block: "start" });
        }
      }
    }

    // Wire preset dropdowns
    if (presetSelectA) {
      presetSelectA.addEventListener("change", () => {
        if (presetSelectA.value) {
          writeSide(fieldsA, presetSelectA.value, presetSelectA);
          scenarioButtons.forEach((b) => b.classList.remove("active"));
          updateComparison();
        }
      });
    }
    if (presetSelectB) {
      presetSelectB.addEventListener("change", () => {
        if (presetSelectB.value) {
          writeSide(fieldsB, presetSelectB.value, presetSelectB);
          scenarioButtons.forEach((b) => b.classList.remove("active"));
          updateComparison();
        }
      });
    }

    // Wire editable inputs on both sides
    function bindSideListeners(fields, selectEl) {
      Object.keys(fields).forEach((k) => {
        const el = fields[k];
        if (!el) return;
        const evt = el.tagName === "SELECT" || el.type === "checkbox" ? "change" : "input";
        el.addEventListener(evt, () => {
          if (selectEl) selectEl.value = "";
          scenarioButtons.forEach((b) => b.classList.remove("active"));
          updateComparison();
        });
      });
    }
    bindSideListeners(fieldsA, presetSelectA);
    bindSideListeners(fieldsB, presetSelectB);

    // Wire band mask checkboxes
    maskCheckboxes.forEach((cb) => {
      cb.addEventListener("change", () => {
        scenarioButtons.forEach((b) => b.classList.remove("active"));
        updateComparison();
      });
    });

    // Wire mask presets
    maskPresetButtons.forEach((btn) => {
      btn.addEventListener("click", () => {
        const key = btn.getAttribute("data-mask-preset");
        if (MASK_PRESETS[key]) {
          applyMask(MASK_PRESETS[key]);
          updateComparison();
        }
      });
    });

    // Wire scenario buttons (both in comparator and in walkthrough section)
    scenarioButtons.forEach((btn) => {
      btn.addEventListener("click", () => {
        applyScenario(btn.getAttribute("data-scenario"), false);
      });
    });
    externalScenarioButtons.forEach((btn) => {
      btn.addEventListener("click", () => {
        applyScenario(btn.getAttribute("data-load-scenario"), true);
      });
    });

    // Initialize default scenario: v2 OpenSSL Fix vs v3 OpenSSL Exception (Result masked OFF)
    applyScenario("openssl-exception", false);
  }

  function boot() {
    initRuler();
    initComparator();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
