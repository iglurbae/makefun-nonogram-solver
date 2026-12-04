// Nonogram solver: exact line deduction over a per-clue automaton, singleton probing,
// belief propagation (plain and reinforced) with batch decimation, exact DFS finishing,
// large-neighbourhood exact repair, min-cost line re-placement, and a profile-DP exact
// endgame over the bad lines of a near-miss grid. Phases run in reserved work slices so
// the exact finishers always get budget. All budgets count work units (line-DP steps),
// never the clock, so two runs write identical bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const DEBUG = !!process.env.NONO_DEBUG;
const dbg = (...args) => { if (DEBUG) console.error(...args); };
const UNK = 0, FIL = 1, EMP = 2;

// ---------- puzzle parsing ----------
function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const head = lines[0].trim().split(/\s+/).map(Number);
  const width = head[0], height = head[1];
  const clue = (l) => {
    const t = l.trim();
    return t === '0' || t === '' ? [] : t.split(/\s+/).map(Number);
  };
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

// ---------- per-clue automaton ----------
// States: gap[j] = waiting to start block j (separator already satisfied),
// inn[j][r] = inside block j with r+1 filled cells placed, END = all blocks done.
function buildAutomaton(clue) {
  const k = clue.length;
  const gap = [], inn = [];
  let n = 0;
  for (let j = 0; j < k; j++) {
    gap.push(n++);
    const arr = [];
    for (let r = 0; r < clue[j]; r++) arr.push(n++);
    inn.push(arr);
  }
  const END = n++;
  const t0 = new Int32Array(n).fill(-1);
  const t1 = new Int32Array(n).fill(-1);
  for (let j = 0; j < k; j++) {
    t0[gap[j]] = gap[j];
    t1[gap[j]] = inn[j][0];
    for (let r = 0; r < clue[j]; r++) {
      const s = inn[j][r];
      if (r + 1 < clue[j]) t1[s] = inn[j][r + 1];
      else t0[s] = j + 1 < k ? gap[j + 1] : END;
    }
  }
  t0[END] = END;
  const start = k === 0 ? END : gap[0];
  const accept = new Uint8Array(n);
  accept[END] = 1;
  if (k > 0) accept[inn[k - 1][clue[k - 1] - 1]] = 1;
  return { n, t0, t1, start, accept };
}

// ---------- solver context per puzzle ----------
function makeSolver(puzzle, workLimit) {
  const W = puzzle.width, H = puzzle.height, N = W * H;
  const rowAutos = puzzle.rows.map(buildAutomaton);
  const colAutos = puzzle.cols.map(buildAutomaton);
  let maxStates = 1, maxL = Math.max(W, H);
  for (const a of rowAutos) if (a.n > maxStates) maxStates = a.n;
  for (const a of colAutos) if (a.n > maxStates) maxStates = a.n;
  const bufSize = (maxL + 1) * maxStates;
  const fwd = new Uint8Array(bufSize);
  const bwd = new Uint8Array(bufSize);
  const alpha = new Float64Array(bufSize);
  const beta = new Float64Array(bufSize);
  const dp = new Float64Array(bufSize);
  const choice = new Int32Array(bufSize);
  const lineBuf = new Int8Array(maxL);
  const lineOut = new Int8Array(maxL);
  const w0 = new Float64Array(maxL);
  const w1 = new Float64Array(maxL);
  const mout = new Float64Array(maxL);
  const cost0 = new Float64Array(maxL);
  const cost1 = new Float64Array(maxL);
  const ctx = { work: 0, limit: workLimit };
  const over = () => ctx.work > ctx.limit;

  // ----- exact line deduction: cells forced by every consistent placement -----
  function exactLine(auto, cells, out) {
    const { n, t0, t1, start, accept } = auto;
    const L = cells.length;
    ctx.work += L * n;
    fwd.fill(0, 0, (L + 1) * n);
    fwd[start] = 1;
    for (let pos = 0; pos < L; pos++) {
      const base = pos * n, nb = (pos + 1) * n, cv = cells[pos];
      for (let s = 0; s < n; s++) {
        if (!fwd[base + s]) continue;
        if (cv !== FIL) { const t = t0[s]; if (t >= 0) fwd[nb + t] = 1; }
        if (cv !== EMP) { const t = t1[s]; if (t >= 0) fwd[nb + t] = 1; }
      }
    }
    bwd.fill(0, 0, (L + 1) * n);
    const lb = L * n;
    let anyAcc = 0;
    for (let s = 0; s < n; s++) { bwd[lb + s] = accept[s]; if (accept[s] && fwd[lb + s]) anyAcc = 1; }
    if (!anyAcc) return false;
    for (let pos = L - 1; pos >= 0; pos--) {
      const base = pos * n, nb = (pos + 1) * n, cv = cells[pos];
      for (let s = 0; s < n; s++) {
        let ok = 0;
        if (cv !== FIL) { const t = t0[s]; if (t >= 0 && bwd[nb + t]) ok = 1; }
        if (!ok && cv !== EMP) { const t = t1[s]; if (t >= 0 && bwd[nb + t]) ok = 1; }
        bwd[base + s] = ok;
      }
    }
    for (let pos = 0; pos < L; pos++) {
      const cv = cells[pos];
      if (cv !== UNK) { out[pos] = cv; continue; }
      const base = pos * n, nb = (pos + 1) * n;
      let can0 = 0, can1 = 0;
      for (let s = 0; s < n; s++) {
        if (!fwd[base + s]) continue;
        const a = t0[s]; if (a >= 0 && bwd[nb + a]) can0 = 1;
        const b = t1[s]; if (b >= 0 && bwd[nb + b]) can1 = 1;
        if (can0 && can1) break;
      }
      if (!can0 && !can1) return false;
      out[pos] = can0 && can1 ? UNK : can1 ? FIL : EMP;
    }
    return true;
  }

  function lineClueOf(cells, len) {
    const out = [];
    let run = 0;
    for (let i = 0; i < len; i++) {
      if (cells[i] === FIL) run++;
      else if (run > 0) { out.push(run); run = 0; }
    }
    if (run > 0) out.push(run);
    return out;
  }
  const sameClue = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);

  function verify(grid) {
    for (let y = 0; y < H; y++) {
      if (!sameClue(lineClueOf(grid.subarray(y * W, (y + 1) * W), W), puzzle.rows[y])) return false;
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) lineBuf[y] = grid[y * W + x];
      if (!sameClue(lineClueOf(lineBuf, H), puzzle.cols[x])) return false;
    }
    return true;
  }

  function badLineCount(grid) {
    let bad = 0;
    for (let y = 0; y < H; y++) {
      if (!sameClue(lineClueOf(grid.subarray(y * W, (y + 1) * W), W), puzzle.rows[y])) bad++;
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) lineBuf[y] = grid[y * W + x];
      if (!sameClue(lineClueOf(lineBuf, H), puzzle.cols[x])) bad++;
    }
    return bad;
  }

  function countUnknown(grid) {
    let u = 0;
    for (let i = 0; i < N; i++) if (grid[i] === UNK) u++;
    return u;
  }

  // ----- propagation to a fixed point, dirty-line queues -----
  function propagate(grid, initRows, initCols) {
    const rq = [], cq = [];
    const inR = new Uint8Array(H), inC = new Uint8Array(W);
    const pushR = (y) => { if (!inR[y]) { inR[y] = 1; rq.push(y); } };
    const pushC = (x) => { if (!inC[x]) { inC[x] = 1; cq.push(x); } };
    if (initRows) { for (let y = 0; y < H; y++) if (initRows[y]) pushR(y); }
    else { for (let y = 0; y < H; y++) pushR(y); }
    if (initCols) { for (let x = 0; x < W; x++) if (initCols[x]) pushC(x); }
    else { for (let x = 0; x < W; x++) pushC(x); }
    let rh = 0, ch = 0;
    while (rh < rq.length || ch < cq.length) {
      while (rh < rq.length) {
        const y = rq[rh++]; inR[y] = 0;
        const cells = grid.subarray(y * W, (y + 1) * W);
        let unk = 0;
        for (let x = 0; x < W; x++) if (cells[x] === UNK) unk++;
        if (unk === 0) {
          if (!sameClue(lineClueOf(cells, W), puzzle.rows[y])) return 'contradiction';
          continue;
        }
        if (!exactLine(rowAutos[y], cells, lineOut)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (lineOut[x] !== cells[x]) { grid[y * W + x] = lineOut[x]; pushC(x); }
        }
        if (over()) return 'budget';
      }
      while (ch < cq.length) {
        const x = cq[ch++]; inC[x] = 0;
        let unk = 0;
        for (let y = 0; y < H; y++) { lineBuf[y] = grid[y * W + x]; if (lineBuf[y] === UNK) unk++; }
        if (unk === 0) {
          if (!sameClue(lineClueOf(lineBuf, H), puzzle.cols[x])) return 'contradiction';
          continue;
        }
        if (!exactLine(colAutos[x], lineBuf.subarray(0, H), lineOut)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (lineOut[y] !== lineBuf[y]) { grid[y * W + x] = lineOut[y]; pushR(y); }
        }
        if (over()) return 'budget';
      }
    }
    for (let i = 0; i < N; i++) if (grid[i] === UNK) return 'stuck';
    return verify(grid) ? 'solved' : 'contradiction';
  }

  function trialGrid(grid, cell, value) {
    const g = grid.slice();
    g[cell] = value;
    const dr = new Uint8Array(H), dc = new Uint8Array(W);
    dr[(cell / W) | 0] = 1; dc[cell % W] = 1;
    const status = propagate(g, dr, dc);
    return { grid: g, status };
  }

  // ----- singleton probing: failed literals + agreement of both trials -----
  function probe(grid) {
    let st = propagate(grid, null, null);
    if (st !== 'stuck') return st;
    for (let moved = true; moved;) {
      moved = false;
      // order unknowns by constrainedness (fewest unknowns in row+col first)
      const rowUnk = new Int32Array(H), colUnk = new Int32Array(W);
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (grid[y * W + x] === UNK) { rowUnk[y]++; colUnk[x]++; }
      const cells = [];
      for (let c = 0; c < N; c++) if (grid[c] === UNK) cells.push(c);
      cells.sort((a, b) => {
        const sa = rowUnk[(a / W) | 0] + colUnk[a % W];
        const sb = rowUnk[(b / W) | 0] + colUnk[b % W];
        return sa - sb || a - b;
      });
      for (const cell of cells) {
        if (grid[cell] !== UNK) continue;
        if (over()) return 'budget';
        const a = trialGrid(grid, cell, FIL);
        if (a.status === 'solved') { grid.set(a.grid); return 'solved'; }
        if (a.status === 'budget') return 'budget';
        const b = trialGrid(grid, cell, EMP);
        if (b.status === 'budget') return 'budget';
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        let changed = false;
        if (a.status === 'contradiction') { grid.set(b.grid); changed = true; }
        else if (b.status === 'contradiction') { grid.set(a.grid); changed = true; }
        else {
          for (let i = 0; i < N; i++) {
            if (grid[i] === UNK && a.grid[i] !== UNK && a.grid[i] === b.grid[i]) { grid[i] = a.grid[i]; changed = true; }
          }
          if (changed) {
            st = propagate(grid, null, null);
            if (st !== 'stuck') return st;
          }
        }
        if (changed) moved = true;
      }
    }
    return 'stuck';
  }

  // ----- exact DFS with belief-ordered values -----
  function branchCell(grid) {
    const rowUnk = new Int32Array(H), colUnk = new Int32Array(W);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (grid[y * W + x] === UNK) { rowUnk[y]++; colUnk[x]++; }
    let best = -1, bestScore = Infinity;
    for (let c = 0; c < N; c++) {
      if (grid[c] !== UNK) continue;
      const s = rowUnk[(c / W) | 0] + colUnk[c % W];
      if (s < bestScore) { bestScore = s; best = c; }
    }
    return best;
  }

  function dfs(rootGrid, beliefs) {
    const stack = [{ grid: rootGrid.slice(), rows: null, cols: null }];
    while (stack.length > 0) {
      if (over()) return { status: 'budget', grid: null };
      const node = stack.pop();
      const g = node.grid;
      const st = propagate(g, node.rows, node.cols);
      if (st === 'solved') return { status: 'solved', grid: g };
      if (st === 'contradiction') continue;
      if (st === 'budget') return { status: 'budget', grid: null };
      const cell = branchCell(g);
      if (cell < 0) continue;
      const bel = beliefs ? beliefs[cell] : 0.5;
      const order = bel >= 0.5 ? [EMP, FIL] : [FIL, EMP]; // pushed reversed: preferred popped first
      for (const v of order) {
        const child = g.slice();
        child[cell] = v;
        const dr = new Uint8Array(H), dc = new Uint8Array(W);
        dr[(cell / W) | 0] = 1; dc[cell % W] = 1;
        stack.push({ grid: child, rows: dr, cols: dc });
      }
    }
    return { status: 'unsat', grid: null };
  }

  // ----- belief propagation -----
  function lineMarginals(auto, L, cw0, cw1, out) {
    const { n, t0, t1, start, accept } = auto;
    ctx.work += 3 * L * n;
    alpha.fill(0, 0, (L + 1) * n);
    alpha[start] = 1;
    for (let pos = 0; pos < L; pos++) {
      const base = pos * n, nb = (pos + 1) * n;
      let sum = 0;
      for (let s = 0; s < n; s++) {
        const a = alpha[base + s];
        if (a === 0) continue;
        const s0 = t0[s]; if (s0 >= 0) { const v = a * cw0[pos]; alpha[nb + s0] += v; sum += v; }
        const s1 = t1[s]; if (s1 >= 0) { const v = a * cw1[pos]; alpha[nb + s1] += v; sum += v; }
      }
      if (sum === 0) return false;
      const inv = 1 / sum;
      for (let s = 0; s < n; s++) alpha[nb + s] *= inv;
    }
    beta.fill(0, 0, (L + 1) * n);
    const lb = L * n;
    for (let s = 0; s < n; s++) if (accept[s]) beta[lb + s] = 1;
    for (let pos = L - 1; pos >= 0; pos--) {
      const base = pos * n, nb = (pos + 1) * n;
      let sum = 0;
      for (let s = 0; s < n; s++) {
        let v = 0;
        const s0 = t0[s]; if (s0 >= 0) v += cw0[pos] * beta[nb + s0];
        const s1 = t1[s]; if (s1 >= 0) v += cw1[pos] * beta[nb + s1];
        beta[base + s] = v; sum += v;
      }
      if (sum === 0) return false;
      const inv = 1 / sum;
      for (let s = 0; s < n; s++) beta[base + s] *= inv;
    }
    for (let pos = 0; pos < L; pos++) {
      const base = pos * n, nb = (pos + 1) * n;
      let p0 = 0, p1 = 0;
      for (let s = 0; s < n; s++) {
        const a = alpha[base + s];
        if (a === 0) continue;
        const s0 = t0[s]; if (s0 >= 0) p0 += a * beta[nb + s0];
        const s1 = t1[s]; if (s1 >= 0) p1 += a * beta[nb + s1];
      }
      const tot = p0 + p1;
      out[pos] = tot > 0 ? p1 / tot : 0.5;
    }
    return true;
  }

  const sig = (x) => 1 / (1 + Math.exp(-x));
  const logit = (x) => { const v = Math.min(1 - 1e-9, Math.max(1e-9, x)); return Math.log(v / (1 - v)); };

  function newBpState() {
    return { mr: new Float64Array(N).fill(0.5), mc: new Float64Array(N).fill(0.5), field: new Float64Array(N) };
  }

  function bpSweeps(grid, state, maxSweeps, damp, reinf, tol) {
    const { mr, mc, field } = state;
    let bestBadSeen = Infinity, staleChecks = 0;
    for (let sweep = 0; sweep < maxSweeps; sweep++) {
      if (over()) break;
      let maxDelta = 0;
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          const c = y * W + x;
          if (grid[c] === FIL) { w1[x] = 1; w0[x] = 0; }
          else if (grid[c] === EMP) { w1[x] = 0; w0[x] = 1; }
          else { const mm = reinf > 0 ? sig(logit(mc[c]) + field[c]) : mc[c]; w1[x] = mm; w0[x] = 1 - mm; }
        }
        if (!lineMarginals(rowAutos[y], W, w0, w1, mout)) continue;
        for (let x = 0; x < W; x++) {
          const c = y * W + x;
          const nv = (1 - damp) * mout[x] + damp * mr[c];
          const d = Math.abs(nv - mr[c]);
          if (d > maxDelta) maxDelta = d;
          mr[c] = nv;
        }
      }
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) {
          const c = y * W + x;
          if (grid[c] === FIL) { w1[y] = 1; w0[y] = 0; }
          else if (grid[c] === EMP) { w1[y] = 0; w0[y] = 1; }
          else { const mm = reinf > 0 ? sig(logit(mr[c]) + field[c]) : mr[c]; w1[y] = mm; w0[y] = 1 - mm; }
        }
        if (!lineMarginals(colAutos[x], H, w0, w1, mout)) continue;
        for (let y = 0; y < H; y++) {
          const c = y * W + x;
          const nv = (1 - damp) * mout[y] + damp * mc[c];
          const d = Math.abs(nv - mc[c]);
          if (d > maxDelta) maxDelta = d;
          mc[c] = nv;
        }
      }
      if (reinf > 0) {
        for (let c = 0; c < N; c++) {
          if (grid[c] !== UNK) continue;
          const a = mr[c] * mc[c], b = (1 - mr[c]) * (1 - mc[c]);
          const bel = a / (a + b);
          field[c] += reinf * (2 * bel - 1);
          if (field[c] > 8) field[c] = 8;
          else if (field[c] < -8) field[c] = -8;
        }
      }
      if (maxDelta < tol) break;
      if (reinf > 0 && sweep % 25 === 24) {
        const bel = beliefsOf(grid, state, true);
        const bad = badLineCount(thresholdGrid(grid, bel));
        if (bad < bestBadSeen) { bestBadSeen = bad; staleChecks = 0; }
        else if (++staleChecks >= 3) break;
      }
    }
  }

  function beliefsOf(grid, state, useField) {
    const { mr, mc, field } = state;
    const out = new Float64Array(N);
    for (let c = 0; c < N; c++) {
      if (grid[c] === FIL) { out[c] = 1; continue; }
      if (grid[c] === EMP) { out[c] = 0; continue; }
      const a = mr[c] * mc[c], b = (1 - mr[c]) * (1 - mc[c]);
      const bel = a / (a + b);
      out[c] = useField ? sig(logit(bel) + field[c]) : bel;
    }
    return out;
  }

  function thresholdGrid(grid, beliefs) {
    const g = grid.slice();
    for (let c = 0; c < N; c++) if (g[c] === UNK) g[c] = beliefs[c] >= 0.5 ? FIL : EMP;
    return g;
  }

  // ----- batch decimation driven by BP beliefs (refreshed or static) -----
  function decimate(grid, state, opts) {
    const { damp, batchCapFrac, biasGate, dfsThreshold, refresh } = opts;
    const stack = [];
    let rounds = 0;
    let troubles = 0;
    while (countUnknown(grid) > 0 && rounds < 140) {
      if (troubles > 80) return 'stuck';
      if (over()) return 'budget';
      rounds++;
      let beliefs;
      if (refresh) {
        bpSweeps(grid, state, rounds === 1 ? 40 : 7, damp, 0, 1e-3);
        beliefs = beliefsOf(grid, state, false);
      } else {
        beliefs = state.staticBeliefs;
      }
      const cand = thresholdGrid(grid, beliefs);
      if (verify(cand)) { grid.set(cand); return 'solved'; }
      const unkNow = countUnknown(grid);
      if (unkNow <= dfsThreshold) {
        const g2 = grid.slice();
        const pst = probe(g2);
        if (pst === 'solved') { grid.set(g2); return 'solved'; }
        if (pst === 'budget') return 'budget';
        if (pst === 'stuck') {
          const r = dfs(g2, beliefs);
          if (r.status === 'solved') { grid.set(r.grid); return 'solved'; }
          if (r.status === 'budget') return 'budget';
        }
        // unsat under current decimation decisions: backtrack one frame
        troubles++;
        if (stack.length === 0) return 'unsat';
        const fr = stack.pop();
        grid.set(fr.snap);
        const last = fr.cells[fr.cells.length - 1];
        grid[last.c] = last.v === FIL ? EMP : FIL;
        const st2 = propagate(grid, null, null);
        if (st2 === 'solved') return 'solved';
        continue;
      }
      const unkList = [];
      for (let c = 0; c < N; c++) if (grid[c] === UNK) unkList.push(c);
      unkList.sort((a, b) => (Math.abs(beliefs[b] - 0.5) - Math.abs(beliefs[a] - 0.5)) || (a - b));
      let batch = 0;
      const cap = Math.max(1, Math.floor(unkList.length * batchCapFrac));
      while (batch < unkList.length && batch < cap && Math.abs(beliefs[unkList[batch]] - 0.5) > biasGate) batch++;
      if (batch === 0) batch = 1;
      let placed = false;
      while (batch >= 1) {
        const snap = grid.slice();
        const cells = [];
        for (let i = 0; i < batch; i++) {
          const c = unkList[i];
          cells.push({ c, v: beliefs[c] >= 0.5 ? FIL : EMP });
        }
        for (const { c, v } of cells) grid[c] = v;
        const dr = new Uint8Array(H), dc = new Uint8Array(W);
        for (const { c } of cells) { dr[(c / W) | 0] = 1; dc[c % W] = 1; }
        const st = propagate(grid, dr, dc);
        if (st === 'contradiction') {
          troubles++;
          grid.set(snap);
          if (batch === 1) {
            const { c, v } = cells[0];
            const fv = v === FIL ? EMP : FIL;
            grid[c] = fv;
            const dr2 = new Uint8Array(H), dc2 = new Uint8Array(W);
            dr2[(c / W) | 0] = 1; dc2[c % W] = 1;
            const st2 = propagate(grid, dr2, dc2);
            if (st2 === 'contradiction') {
              grid.set(snap);
              if (stack.length === 0) return 'unsat';
              const fr = stack.pop();
              grid.set(fr.snap);
              const last = fr.cells[fr.cells.length - 1];
              grid[last.c] = last.v === FIL ? EMP : FIL;
              const st3 = propagate(grid, null, null);
              if (st3 === 'solved') return 'solved';
              placed = true;
              break;
            }
            if (st2 === 'solved') return 'solved';
            stack.push({ snap, cells: [{ c, v: fv }] });
            placed = true;
            break;
          }
          batch = Math.max(1, batch >> 1);
          continue;
        }
        if (st === 'solved') return 'solved';
        if (st === 'budget') { grid.set(snap); return 'budget'; }
        stack.push({ snap, cells });
        placed = true;
        break;
      }
      if (!placed) return 'stuck';
    }
    return countUnknown(grid) === 0 && verify(grid) ? 'solved' : 'stuck';
  }

  // ----- min-cost line placement (for repair) -----
  function bestPlacement(auto, L, cc0, cc1) {
    const { n, t0, t1, start, accept } = auto;
    ctx.work += L * n;
    dp.fill(Infinity, 0, (L + 1) * n);
    dp[start] = 0;
    for (let pos = 0; pos < L; pos++) {
      const base = pos * n, nb = (pos + 1) * n;
      for (let s = 0; s < n; s++) {
        const cur = dp[base + s];
        if (cur === Infinity) continue;
        const s0 = t0[s];
        if (s0 >= 0) { const v = cur + cc0[pos]; if (v < dp[nb + s0]) { dp[nb + s0] = v; choice[nb + s0] = s * 2; } }
        const s1 = t1[s];
        if (s1 >= 0) { const v = cur + cc1[pos]; if (v < dp[nb + s1]) { dp[nb + s1] = v; choice[nb + s1] = s * 2 + 1; } }
      }
    }
    let best = Infinity, bs = -1;
    const lb = L * n;
    for (let s = 0; s < n; s++) if (accept[s] && dp[lb + s] < best) { best = dp[lb + s]; bs = s; }
    if (bs < 0) return null;
    const out = new Int8Array(L);
    let s = bs;
    for (let pos = L - 1; pos >= 0; pos--) {
      const ch = choice[(pos + 1) * n + s];
      out[pos] = ch & 1;
      s = ch >> 1;
    }
    return out;
  }

  function mulberry32(seed) {
    let a = seed >>> 0;
    return () => {
      a = (a + 0x6D2B79F5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  // ----- local repair: re-place bad lines at min cost, seeded perturbations -----
  function repair(candGrid, beliefs, seed) {
    const grid = candGrid.slice(); // complete grid, FIL/EMP
    const rnd = mulberry32(seed);
    const badRowsOf = (g) => {
      const br = [], bc = [];
      for (let y = 0; y < H; y++) if (!sameClue(lineClueOf(g.subarray(y * W, (y + 1) * W), W), puzzle.rows[y])) br.push(y);
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) lineBuf[y] = g[y * W + x];
        if (!sameClue(lineClueOf(lineBuf, H), puzzle.cols[x])) bc.push(x);
      }
      return { br, bc };
    };
    let { br, bc } = badRowsOf(grid);
    let bestBad = br.length + bc.length;
    let bestGrid = grid.slice();
    if (bestBad === 0) return { status: 'solved', grid };
    let stall = 0;
    for (let iter = 0; iter < 4000; iter++) {
      if (over()) break;
      const badColSet = new Set(bc);
      let improved = false;
      for (const y of br) {
        for (let x = 0; x < W; x++) {
          const cur = grid[y * W + x];
          const wgt = badColSet.has(x) ? 1 : 4;
          const bel = beliefs ? beliefs[y * W + x] : 0.5;
          cost0[x] = (cur === EMP ? 0 : wgt) + 0.02 * bel;
          cost1[x] = (cur === FIL ? 0 : wgt) + 0.02 * (1 - bel);
        }
        const pl = bestPlacement(rowAutos[y], W, cost0, cost1);
        if (!pl) continue;
        let flips = 0;
        for (let x = 0; x < W; x++) if ((pl[x] === 1 ? FIL : EMP) !== grid[y * W + x]) flips++;
        if (flips === 0) continue;
        for (let x = 0; x < W; x++) grid[y * W + x] = pl[x] === 1 ? FIL : EMP;
        improved = true;
      }
      ({ br, bc } = badRowsOf(grid));
      const badRowSet = new Set(br);
      for (const x of bc) {
        for (let y = 0; y < H; y++) {
          const cur = grid[y * W + x];
          const wgt = badRowSet.has(y) ? 1 : 4;
          const bel = beliefs ? beliefs[y * W + x] : 0.5;
          cost0[y] = (cur === EMP ? 0 : wgt) + 0.02 * bel;
          cost1[y] = (cur === FIL ? 0 : wgt) + 0.02 * (1 - bel);
        }
        const pl = bestPlacement(colAutos[x], H, cost0, cost1);
        if (!pl) continue;
        let flips = 0;
        for (let y = 0; y < H; y++) if ((pl[y] === 1 ? FIL : EMP) !== grid[y * W + x]) flips++;
        if (flips === 0) continue;
        for (let y = 0; y < H; y++) grid[y * W + x] = pl[y] === 1 ? FIL : EMP;
        improved = true;
      }
      ({ br, bc } = badRowsOf(grid));
      const tot = br.length + bc.length;
      if (tot === 0) return { status: 'solved', grid };
      if (tot < bestBad) { bestBad = tot; bestGrid = grid.slice(); stall = 0; }
      else stall++;
      if (stall >= 4 || !improved) {
        // structured perturbation: re-place one bad line with noisy costs
        grid.set(bestGrid);
        ({ br, bc } = badRowsOf(grid));
        const badLines = [];
        for (const y of br) badLines.push({ row: true, idx: y });
        for (const x of bc) badLines.push({ row: false, idx: x });
        if (badLines.length === 0) return { status: 'solved', grid };
        const pick = badLines[Math.floor(rnd() * badLines.length)];
        if (pick.row) {
          const y = pick.idx;
          for (let x = 0; x < W; x++) { const cur = grid[y * W + x]; const nz = rnd() * 2.5; cost0[x] = (cur === EMP ? 0 : 1) + nz; cost1[x] = (cur === FIL ? 0 : 1) + nz; }
          const pl = bestPlacement(rowAutos[y], W, cost0, cost1);
          if (pl) for (let x = 0; x < W; x++) grid[y * W + x] = pl[x] === 1 ? FIL : EMP;
        } else {
          const x = pick.idx;
          for (let y = 0; y < H; y++) { const cur = grid[y * W + x]; const nz = rnd() * 2.5; cost0[y] = (cur === EMP ? 0 : 1) + nz; cost1[y] = (cur === FIL ? 0 : 1) + nz; }
          const pl = bestPlacement(colAutos[x], H, cost0, cost1);
          if (pl) for (let y = 0; y < H; y++) grid[y * W + x] = pl[y] === 1 ? FIL : EMP;
        }
        ({ br, bc } = badRowsOf(grid));
        stall = 0;
      }
    }
    return { status: 'stuck', grid: bestGrid, bad: bestBad };
  }

  // ----- large-neighbourhood exact repair around a candidate -----
  function lns(candidate, beliefs) {
    const br = [], bc = [];
    for (let y = 0; y < H; y++) if (!sameClue(lineClueOf(candidate.subarray(y * W, (y + 1) * W), W), puzzle.rows[y])) br.push(y);
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) lineBuf[y] = candidate[y * W + x];
      if (!sameClue(lineClueOf(lineBuf, H), puzzle.cols[x])) bc.push(x);
    }
    if (br.length === 0 && bc.length === 0) return { status: 'solved', grid: candidate };
    const order = [...Array(N).keys()].sort((a, b) => (Math.abs(beliefs[a] - 0.5) - Math.abs(beliefs[b] - 0.5)) || (a - b));
    // line scores: least-confident lines first (whole-line neighbourhoods)
    const lineScore = [];
    for (let y = 0; y < H; y++) {
      let s = 0;
      for (let x = 0; x < W; x++) s += 0.5 - Math.abs(beliefs[y * W + x] - 0.5);
      lineScore.push({ row: true, idx: y, s });
    }
    for (let x = 0; x < W; x++) {
      let s = 0;
      for (let y = 0; y < H; y++) s += 0.5 - Math.abs(beliefs[y * W + x] - 0.5);
      lineScore.push({ row: false, idx: x, s });
    }
    lineScore.sort((a, b) => b.s - a.s || (a.row === b.row ? a.idx - b.idx : a.row ? -1 : 1));
    const plans = [];
    for (const e of [0, 150, 500, 1200, 2400, 3600]) plans.push({ cells: e, lines: 0 });
    for (const t of [3, 8, 20, 40]) plans.push({ cells: 0, lines: t });
    for (const plan of plans) {
      if (over()) return { status: 'budget', grid: null };
      const suspect = new Uint8Array(N);
      for (const y of br) for (let x = 0; x < W; x++) suspect[y * W + x] = 1;
      for (const x of bc) for (let y = 0; y < H; y++) suspect[y * W + x] = 1;
      const lim = Math.min(plan.cells, N);
      for (let i = 0; i < lim; i++) suspect[order[i]] = 1;
      for (let i = 0; i < plan.lines && i < lineScore.length; i++) {
        const ls = lineScore[i];
        if (ls.row) { for (let x = 0; x < W; x++) suspect[ls.idx * W + x] = 1; }
        else { for (let y = 0; y < H; y++) suspect[y * W + ls.idx] = 1; }
      }
      const g = new Int8Array(N);
      let nSus = 0;
      for (let c = 0; c < N; c++) { g[c] = suspect[c] ? UNK : candidate[c]; if (suspect[c]) nSus++; }
      const pst = propagate(g, null, null);
      if (pst === 'solved') return { status: 'solved', grid: g };
      if (pst === 'contradiction') continue;
      if (pst === 'budget') return { status: 'budget', grid: null };
      let g2 = g.slice();
      {
        const savedLimit = ctx.limit;
        ctx.limit = Math.min(savedLimit, ctx.work + 20_000_000);
        const prst = probe(g2);
        ctx.limit = savedLimit;
        if (prst === 'solved') return { status: 'solved', grid: g2 };
        if (prst === 'contradiction') continue;
        if (over()) return { status: 'budget', grid: null };
      }
      const r = dfs(g2, beliefs);
      if (r.status === 'solved') return { status: 'solved', grid: r.grid };
      if (r.status === 'budget') return { status: 'budget', grid: null };
      // unsat in this neighbourhood: expand
    }
    return { status: 'unsat', grid: null };
  }

  // ----- profile DP: exact endgame when only a few lines are bad -----
  // Free lines (rows when isRow, else columns) are re-solved exactly: sweep the
  // crossing lines, enumerate each crossing line's valid patterns over the free
  // cells, and track the free lines' automaton states. All other cells stay fixed.
  function profileDP(candidate, freeIdx, isRow) {
    const k = freeIdx.length;
    if (k === 0) return badLineCount(candidate) === 0 ? candidate : null;
    if (k > 12) return null;
    const crossCount = isRow ? W : H;
    const crossLen = isRow ? H : W;
    const freeAutos = freeIdx.map((i) => (isRow ? rowAutos[i] : colAutos[i]));
    const crossClues = isRow ? puzzle.cols : puzzle.rows;
    const cellAt = (fi, ci) => (isRow ? candidate[freeIdx[fi] * W + ci] : candidate[ci * W + freeIdx[fi]]);
    const crossCells = new Int8Array(crossLen);
    const crossPatterns = [];
    for (let ci = 0; ci < crossCount; ci++) {
      for (let t = 0; t < crossLen; t++) crossCells[t] = isRow ? candidate[t * W + ci] : candidate[ci * W + t];
      const pats = [];
      const total = 1 << k;
      for (let mask = 0; mask < total; mask++) {
        for (let i = 0; i < k; i++) crossCells[freeIdx[i]] = (mask >> i) & 1 ? FIL : EMP;
        if (sameClue(lineClueOf(crossCells, crossLen), crossClues[ci])) pats.push(mask);
      }
      ctx.work += total * crossLen;
      if (pats.length === 0) return null;
      crossPatterns.push(pats);
    }
    const keyOf = (states) => states.join(',');
    let cur = new Map();
    cur.set(keyOf(freeAutos.map((a) => a.start)), null);
    const layers = [cur];
    for (let ci = 0; ci < crossCount; ci++) {
      if (over()) return null;
      const next = new Map();
      for (const key of cur.keys()) {
        const states = key.split(',').map(Number);
        for (const mask of crossPatterns[ci]) {
          const ns = new Array(k);
          let ok = true;
          for (let i = 0; i < k; i++) {
            const t = ((mask >> i) & 1) ? freeAutos[i].t1[states[i]] : freeAutos[i].t0[states[i]];
            if (t < 0) { ok = false; break; }
            ns[i] = t;
          }
          if (!ok) continue;
          const nk = keyOf(ns);
          if (!next.has(nk)) next.set(nk, { prev: key, mask });
        }
        ctx.work += crossPatterns[ci].length * k;
      }
      if (next.size === 0 || next.size > 400000) return null;
      layers.push(next);
      cur = next;
    }
    let endKey = null;
    for (const key of cur.keys()) {
      const states = key.split(',').map(Number);
      if (states.every((s, i) => freeAutos[i].accept[s])) { endKey = key; break; }
    }
    if (!endKey) return null;
    const out = candidate.slice();
    let key = endKey;
    for (let ci = crossCount - 1; ci >= 0; ci--) {
      const rec = layers[ci + 1].get(key);
      for (let i = 0; i < k; i++) {
        const v = (rec.mask >> i) & 1 ? FIL : EMP;
        if (isRow) out[freeIdx[i] * W + ci] = v;
        else out[ci * W + freeIdx[i]] = v;
      }
      key = rec.prev;
    }
    return verify(out) ? out : null;
  }

  // exact endgame on a near-miss grid: profile DP over its bad lines (+ neighbours)
  function profileFinish(cand) {
    const badRows = [], badCols = [];
    for (let y = 0; y < H; y++) if (!sameClue(lineClueOf(cand.subarray(y * W, (y + 1) * W), W), puzzle.rows[y])) badRows.push(y);
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) lineBuf[y] = cand[y * W + x];
      if (!sameClue(lineClueOf(lineBuf, H), puzzle.cols[x])) badCols.push(x);
    }
    if (badRows.length === 0 && badCols.length === 0) return cand;
    const expand = (idxs, max) => [...new Set(idxs.flatMap((i) => [i - 1, i, i + 1].filter((v) => v >= 0 && v < max)))].sort((a, b) => a - b);
    const tries = [];
    if (badCols.length === 0) { tries.push({ idx: badRows, isRow: true }); tries.push({ idx: expand(badRows, H), isRow: true }); }
    if (badRows.length === 0) { tries.push({ idx: badCols, isRow: false }); tries.push({ idx: expand(badCols, W), isRow: false }); }
    for (const t of tries) {
      if (t.idx.length === 0 || t.idx.length > 12) continue;
      const r = profileDP(cand, t.idx, t.isRow);
      if (r) return r;
      if (over()) return null;
    }
    return null;
  }

  // ----- orchestration -----
  function solve() {
    const grid = new Int8Array(N);
    let bestComplete = null, bestBad = Infinity;
    const noteCandidate = (g) => {
      const bad = badLineCount(g);
      if (bad < bestBad) { bestBad = bad; bestComplete = g.slice(); }
      return bad === 0;
    };
    let st = propagate(grid, null, null);
    if (st === 'solved') return grid;
    const unk0 = countUnknown(grid);
    dbg('propagate:', st, 'unk', unk0, 'work', ctx.work, '/', ctx.limit);
    if (unk0 <= 500) {
      const g = grid.slice();
      const pst = probe(g);
      if (pst === 'solved') return g;
      if (pst === 'stuck') {
        const r = dfs(g, null);
        if (r.status === 'solved') return r.grid;
      }
      if (over()) return fallback(grid, bestComplete);
    }
    const capTotal = ctx.limit;
    const seedBase = (() => {
      let seed = (W * 1000003) ^ (H * 9176);
      for (const row of puzzle.rows) for (const v of row) seed = (seed * 31 + v) | 0;
      return seed;
    })();
    // run fn with a work slice of frac*capTotal from now; returns fn's result
    const sliced = (frac, fn) => {
      const saved = ctx.limit;
      ctx.limit = Math.min(capTotal, ctx.work + Math.floor(capTotal * frac));
      const r = fn();
      ctx.limit = saved;
      return r;
    };
    // try to fix a near-miss candidate: LNS first (exact, targeted), then repair
    const tryFix = (cand, beliefs, seed) => {
      const bad = badLineCount(cand);
      if (bad === 0) return cand;
      if (bad <= 40) {
        const r = sliced(0.22, () => lns(cand, beliefs));
        dbg(' lns:', r.status, 'work', ctx.work);
        if (r.status === 'solved') return r.grid;
        if (over()) return null;
      }
      const r2 = sliced(0.08, () => repair(cand, beliefs, seed));
      dbg(' repair:', r2.status, 'bad', r2.bad, 'work', ctx.work);
      if (r2.status === 'solved') return r2.grid;
      noteCandidate(r2.grid);
      if (r2.bad <= 12 && !over()) {
        const pf = sliced(0.1, () => profileFinish(r2.grid));
        dbg(' profile:', pf ? 'solved' : 'null', 'work', ctx.work);
        if (pf) return pf;
      }
      if (r2.bad <= 40 && !over()) {
        const r3 = sliced(0.22, () => lns(r2.grid, beliefs));
        dbg(' lns2:', r3.status, 'work', ctx.work);
        if (r3.status === 'solved') return r3.grid;
      }
      return null;
    };
    const plainDecimate = (frac) => {
      const state = newBpState();
      const g = grid.slice();
      const dst = sliced(frac, () => decimate(g, state, { damp: 0.2, batchCapFrac: 0.12, biasGate: 0.495, dfsThreshold: 140, refresh: true }));
      dbg('plain decimate:', dst, 'unk', countUnknown(g), 'work', ctx.work);
      if (dst === 'solved') return g;
      const beliefs = beliefsOf(g, state, false);
      // decimation cut off near the end: finish the partial grid exactly
      if (countUnknown(g) <= 800 && !over()) {
        const g2 = g.slice();
        const pst = sliced(0.12, () => probe(g2));
        dbg(' decimate-finish probe:', pst, 'unk', countUnknown(g2), 'work', ctx.work);
        if (pst === 'solved') return g2;
        if (pst === 'stuck' && !over()) {
          const r = sliced(0.2, () => dfs(g2, beliefs));
          dbg(' decimate-finish dfs:', r.status, 'work', ctx.work);
          if (r.status === 'solved') return r.grid;
        }
      }
      const cand = thresholdGrid(g, beliefs);
      if (noteCandidate(cand)) return cand;
      return null;
    };
    // plain decimation first at every size: it finishes many hard puzzles that
    // candidate-based methods cannot, and its slice keeps the rest affordable
    {
      const r = plainDecimate(unk0 <= 2500 ? 0.45 : 0.65);
      if (r) return r;
      if (over()) return fallback(grid, bestComplete);
    }
    // reinforced BP attempts: candidate, then exact LNS + repair with reserved slices
    const reinfAttempts = [
      { damp: 0.12, reinf: 0.03, sweeps: 170 },
      { damp: 0.2, reinf: 0.02, sweeps: 170 },
      { damp: 0.3, reinf: 0.05, sweeps: 200 },
    ];
    let lastBeliefs = null;
    for (let ai = 0; ai < reinfAttempts.length; ai++) {
      if (over()) break;
      const att = reinfAttempts[ai];
      const state = newBpState();
      const empty = new Int8Array(N);
      sliced(0.18, () => bpSweeps(empty, state, att.sweeps, att.damp, att.reinf, 0));
      const beliefs = beliefsOf(empty, state, true);
      const cand = thresholdGrid(empty, beliefs);
      lastBeliefs = beliefs;
      dbg('reinf attempt', ai, 'candidate bad', badLineCount(cand), 'work', ctx.work);
      if (noteCandidate(cand)) return cand;
      if (over()) break;
      const fixed = tryFix(cand, beliefs, seedBase + ai * 7919);
      if (fixed) return fixed;
      if (over()) break;
      // static decimation guided by these beliefs, capped slice
      const g = grid.slice();
      state.staticBeliefs = beliefs;
      const dst = sliced(0.15, () => decimate(g, state, { damp: att.damp, batchCapFrac: 0.1, biasGate: 0.49, dfsThreshold: 160, refresh: false }));
      dbg(' static decimate:', dst, 'unk', countUnknown(g), 'work', ctx.work);
      if (dst === 'solved') return g;
      const cand2 = thresholdGrid(g, beliefs);
      if (noteCandidate(cand2)) return cand2;
      if (!over() && badLineCount(cand2) <= 40) {
        const fixed2 = tryFix(cand2, beliefs, seedBase + 31337 + ai * 104729);
        if (fixed2) return fixed2;
      }
    }
    // big puzzles get a second decimation chance with whatever is left
    if (unk0 > 2500 && !over()) {
      const r = plainDecimate(0.25);
      if (r) return r;
    }
    // final polish: exact LNS on the best near-miss seen
    if (bestComplete && bestBad <= 24 && !over()) {
      const bel = lastBeliefs ?? new Float64Array(N).fill(0.5);
      const r = sliced(0.3, () => lns(bestComplete, bel));
      dbg(' final lns:', r.status, 'work', ctx.work);
      if (r.status === 'solved') return r.grid;
    }
    if (over()) return fallback(grid, bestComplete);
    // last resort: probing + DFS on the propagated grid
    {
      const g = grid.slice();
      const pst = probe(g);
      if (pst === 'solved') return g;
      if (pst === 'stuck') {
        const r = dfs(g, null);
        if (r.status === 'solved') return r.grid;
      }
    }
    return fallback(grid, bestComplete);
  }

  function fallback(grid, bestComplete) {
    if (bestComplete) return bestComplete;
    const g = grid.slice();
    for (let c = 0; c < N; c++) if (g[c] === UNK) g[c] = EMP;
    return g;
  }

  return { solve, workUsed: () => ctx.work };
}

// ---------- main ----------
const TOTAL_WORK = 1_400_000_000;
const ids = readdirSync(IN_DIR).sort();
const puzzles = ids.map((id) => ({ id, puzzle: readPuzzle(readFileSync(join(IN_DIR, id, 'puzzle.txt'), 'utf8')) }));
const order = [...puzzles].sort((a, b) => {
  const d = a.puzzle.width * a.puzzle.height - b.puzzle.width * b.puzzle.height;
  return d !== 0 ? d : (a.id < b.id ? -1 : 1);
});
let remaining = TOTAL_WORK;
let remainingArea = order.reduce((s, p) => s + p.puzzle.width * p.puzzle.height, 0);
const results = new Map();
for (const { id, puzzle } of order) {
  const area = puzzle.width * puzzle.height;
  const isLast = remainingArea === area;
  let cap;
  if (isLast) cap = remaining;
  else {
    cap = Math.floor(remaining * (area / remainingArea) * 1.15);
    cap = Math.max(cap, 6_000_000);
    cap = Math.min(cap, remaining);
  }
  const solver = makeSolver(puzzle, cap);
  const grid = solver.solve();
  remaining -= solver.workUsed();
  if (remaining < 0) remaining = 0;
  remainingArea -= area;
  results.set(id, { puzzle, grid });
}
for (const { id, puzzle } of puzzles) {
  const { grid } = results.get(id);
  const rows = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FIL ? '#' : '.';
    rows.push(row);
  }
  mkdirSync(join(OUT_DIR, id), { recursive: true });
  writeFileSync(join(OUT_DIR, id, 'solution.txt'), rows.join('\n') + '\n');
}
