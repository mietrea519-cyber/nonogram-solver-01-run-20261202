// Nonogram solver: exact line solving (forward/backward placement DP) to a
// fixed point, then deterministic depth-first search with work-based budgets.
// One run answers every instance in /input/<id>/puzzle.txt by writing
// /output/<id>/solution.txt. No clock, no randomness, no environment input:
// identical input bytes always produce identical output bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------- puzzle I/O
function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

function gridText(width, height, grid) {
  const out = [];
  for (let y = 0; y < height; y++) {
    let row = '';
    for (let x = 0; x < width; x++) row += grid[y * width + x] === 1 ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

// ------------------------------------------------------------- line solving
// A line has length n, block clues c[0..k-1] and known cells (-1/0/1).
// solveLine returns 1 and fills `forced` with the forced value per cell
// (-1 unknown, 0 empty, 1 filled), or 0 on contradiction.
// Method: pref[i][p] = first i blocks fit in cells [0,p) covering every known
// filled cell there; suff[i][p] = last i blocks fit in [p,n) likewise. Both
// are computed in O(k*n) with a sweep over active block starts. A cell can be
// filled iff some block covering it has a feasible head and tail; it can be
// empty iff some split of the blocks leaves it as the gap.
class LineSolver {
  constructor(maxN, maxK) {
    this.maxN = maxN;
    this.maxK = maxK;
    const W = maxN + 1;
    this.pref = new Uint8Array((maxK + 1) * W);
    this.suff = new Uint8Array((maxK + 1) * W);
    this.zeroPref = new Int32Array(maxN + 1);
    this.fillPref = new Int32Array(maxN + 1);
    this.rem = new Int32Array(maxN + 2);
    this.diff = new Int32Array(maxN + 1);
    this.nextFill = new Int32Array(maxN + 1);
    this.prevFill = new Int32Array(maxN + 1);
    this.cnt = new Float64Array((maxK + 1) * (maxN + 1));
    this.cev = new Float64Array(maxN + 2);
    this.forced = new Int8Array(maxN);
  }

  // Number of placements of a line consistent with its known cells, capped
  // at cap+1 (returns cap+1 when there are more). O(k*n): cnt[i][p] counts
  // placements of the first i blocks inside [0,p) covering every known
  // filled cell there; a start s contributes cnt[i-1][gap(s)] while
  // p ranges over [s+L, first filled cell at or after s+L]. Counts are
  // saturated at 1e9 (far above any cap) so the running sum stays exact.
  countPlacements(n, clues, cells, cap) {
    const k = clues.length;
    const W = this.maxN + 1;
    const cnt = this.cnt, fp = this.fillPref, zp = this.zeroPref;
    const cev = this.cev, nextFill = this.nextFill;
    zp[0] = 0; fp[0] = 0;
    for (let i = 1; i <= n; i++) {
      zp[i] = zp[i - 1] + (cells[i - 1] === 0 ? 1 : 0);
      fp[i] = fp[i - 1] + (cells[i - 1] === 1 ? 1 : 0);
    }
    nextFill[n] = n;
    for (let i = n - 1; i >= 0; i--) nextFill[i] = cells[i] === 1 ? i : nextFill[i + 1];
    const LIM = 1e9;
    for (let p = 0; p <= n; p++) cnt[p] = fp[p] === 0 ? 1 : 0;
    for (let i = 1; i <= k; i++) {
      const L = clues[i - 1];
      const base = i * W, prev = (i - 1) * W;
      cev.fill(0, 0, n + 2);
      let active = 0;
      for (let p = 0; p <= n; p++) {
        active -= cev[p];
        const s = p - L;
        if (s >= 0 && zp[s + L] - zp[s] === 0 && (s === 0 || cells[s - 1] !== 1)) {
          const c = cnt[prev + (s > 0 ? s - 1 : 0)];
          if (c) {
            active += c;
            if (active > LIM) active = LIM;
            const f = nextFill[s + L];
            if (f < n) cev[f + 1] += c;
          }
        }
        cnt[base + p] = active;
      }
    }
    const total = cnt[k * W + n];
    return total > cap ? cap + 1 : total;
  }

  // cells: Int8Array length n, values -1/0/1. Returns 1 ok, 0 contradiction.
  solve(n, clues, cells) {
    const k = clues.length;
    const W = this.maxN + 1;
    const pref = this.pref, suff = this.suff;
    const zp = this.zeroPref, fp = this.fillPref, rem = this.rem, diff = this.diff;
    const nextFill = this.nextFill, prevFill = this.prevFill;
    zp[0] = 0; fp[0] = 0;
    for (let i = 1; i <= n; i++) {
      zp[i] = zp[i - 1] + (cells[i - 1] === 0 ? 1 : 0);
      fp[i] = fp[i - 1] + (cells[i - 1] === 1 ? 1 : 0);
    }
    nextFill[n] = n;
    for (let i = n - 1; i >= 0; i--) nextFill[i] = cells[i] === 1 ? i : nextFill[i + 1];
    prevFill[0] = cells[0] === 1 ? 0 : -1;
    for (let i = 1; i < n; i++) prevFill[i] = cells[i] === 1 ? i : prevFill[i - 1];
    const noFill = (a, b) => fp[b] - fp[a] === 0; // no known-filled in [a,b)
    const blockOk = (s, L) => zp[s + L] - zp[s] === 0; // no known-empty under block

    // pref[0][p]: no filled cells in [0,p).
    for (let p = 0; p <= n; p++) pref[p] = fp[p] === 0 ? 1 : 0;
    for (let i = 1; i <= k; i++) {
      const L = clues[i - 1];
      const base = i * W, prev = (i - 1) * W;
      rem.fill(0, 0, n + 2);
      let active = 0;
      for (let p = 0; p <= n; p++) {
        active -= rem[p];
        const s = p - L;
        if (s >= 0 && blockOk(s, L) && (s === 0 || cells[s - 1] !== 1) &&
            pref[prev + (s > 0 ? s - 1 : 0)]) {
          active++;
          // stays feasible while no filled cell enters (s+L, p]: first filled
          // at or after s+L is `f`; remove at p = f+1.
          const f = nextFill[s + L];
          if (f < n) rem[f + 1]++;
        }
        pref[base + p] = active > 0 ? 1 : 0;
      }
    }
    if (!pref[k * W + n]) return 0; // no placement at all

    // suff[0][p]: no filled cells in [p,n).
    for (let p = 0; p <= n; p++) suff[p] = fp[n] - fp[p] === 0 ? 1 : 0;
    for (let i = 1; i <= k; i++) {
      const b = k - i; // first of the last i blocks
      const L = clues[b];
      const base = i * W, prev = (i - 1) * W;
      rem.fill(0, 0, n + 2);
      let active = 0;
      for (let p = n; p >= 0; p--) {
        active -= rem[p];
        const s = p;
        if (s + L <= n && blockOk(s, L)) {
          // tail after this block: gap cell then the remaining blocks,
          // or nothing but empty cells when this is the last block.
          const e = s + L;
          let tail = 0;
          if (i === 1) tail = fp[n] - fp[e] === 0 ? 1 : 0;
          else if (e < n && cells[e] !== 1) tail = suff[prev + e + 1];
          if (tail) {
            active++;
            // stays feasible while [p, s) holds no filled cell: remove when
            // p reaches the last filled cell before s.
            const f = s > 0 ? prevFill[s - 1] : -1;
            if (f >= 0) rem[f]++;
          }
        }
        suff[base + p] = active > 0 ? 1 : 0;
      }
    }

    // canFill via difference array over every feasible block placement.
    diff.fill(0, 0, n + 1);
    for (let i = 0; i < k; i++) {
      const L = clues[i];
      const pb = i * W;
      for (let s = 0; s + L <= n; s++) {
        if (!blockOk(s, L) || (s > 0 && cells[s - 1] === 1)) continue;
        if (!pref[pb + (s > 0 ? s - 1 : 0)]) continue;
        const e = s + L;
        let tail = 0;
        if (i === k - 1) tail = fp[n] - fp[e] === 0 ? 1 : 0;
        else if (e < n && cells[e] !== 1) tail = suff[(k - i - 1) * W + e + 1];
        if (!tail) continue;
        diff[s]++;
        diff[e]--;
      }
    }
    const forced = this.forced;
    let run = 0;
    for (let j = 0; j < n; j++) {
      run += diff[j];
      const canFill = run > 0;
      // can be empty: some split leaves cell j as the gap.
      let canEmpty = false;
      for (let i = 0; i <= k; i++) {
        if (pref[i * W + j] && suff[(k - i) * W + j + 1]) { canEmpty = true; break; }
      }
      if (!canFill && !canEmpty) return 0;
      if (cells[j] === 1 && !canFill) return 0;
      if (cells[j] === 0 && !canEmpty) return 0;
      forced[j] = cells[j] !== -1 ? cells[j] : canFill ? (canEmpty ? -1 : 1) : 0;
    }
    return 1;
  }
}

// ------------------------------------------------------------------- solving
// Budget is counted in line solves (deterministic work), never wall time.
let lineSolves = 0;
let solveBudget = 0;

function propagate(puzzle, grid, ls) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowLine = new Int8Array(W);
  const colLine = new Int8Array(H);
  const rowDirty = new Uint8Array(H).fill(1);
  const colDirty = new Uint8Array(W).fill(1);
  let changed = true;
  while (changed) {
    changed = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      for (let x = 0; x < W; x++) rowLine[x] = grid[y * W + x];
      if (++lineSolves > solveBudget) return 'budget';
      if (!ls.solve(W, rows[y], rowLine)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        const f = ls.forced[x];
        if (f !== -1 && grid[y * W + x] === -1) {
          grid[y * W + x] = f;
          colDirty[x] = 1;
          changed = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      for (let y = 0; y < H; y++) colLine[y] = grid[y * W + x];
      if (++lineSolves > solveBudget) return 'budget';
      if (!ls.solve(H, cols[x], colLine)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        const f = ls.forced[y];
        if (f !== -1 && grid[y * W + x] === -1) {
          grid[y * W + x] = f;
          rowDirty[y] = 1;
          changed = true;
        }
      }
    }
  }
  return 'stalled';
}

// Pick the most constrained unknown cell: the line (row or column) with the
// fewest unknown cells, its first unknown cell. Deterministic order.
function pickCell(puzzle, grid) {
  const { width: W, height: H } = puzzle;
  let best = null; // [unknownCount, y, x]
  for (let y = 0; y < H; y++) {
    let u = 0, fx = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === -1) { u++; if (fx < 0) fx = x; }
    }
    if (u > 0 && (!best || u < best[0])) best = [u, y, fx];
    if (best && best[0] === 1) break;
  }
  for (let x = 0; x < W; x++) {
    let u = 0, fy = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === -1) { u++; if (fy < 0) fy = y; }
    }
    if (u > 0 && (!best || u < best[0])) best = [u, fy, x];
    if (best && best[0] === 1) break;
  }
  return best ? [best[1], best[2]] : null;
}

function isSolved(grid) {
  for (let i = 0; i < grid.length; i++) if (grid[i] === -1) return false;
  return true;
}

// Enumerate every placement of a line consistent with its known cells, up to
// `cap` placements; returns null when there are more than `cap` (the caller
// then treats the line as too loose to branch on). A placement is an
// Int8Array of 0/1 of the line's length.
function enumeratePlacements(n, clues, cells, cap) {
  const k = clues.length;
  const out = [];
  const cur = new Int8Array(n); // filled cells of the placement so far
  const zp = new Int32Array(n + 1), fp = new Int32Array(n + 1);
  for (let i = 1; i <= n; i++) {
    zp[i] = zp[i - 1] + (cells[i - 1] === 0 ? 1 : 0);
    fp[i] = fp[i - 1] + (cells[i - 1] === 1 ? 1 : 0);
  }
  let steps = 0;
  const minLen = new Int32Array(k + 1); // min cells blocks i.. need, gaps incl.
  for (let i = k - 1; i >= 0; i--) minLen[i] = minLen[i + 1] + clues[i] + (i + 1 < k ? 1 : 0);
  // noFill(a,b): no known-filled cell in [a,b); noEmpty(a,b): none known-empty.
  const noFill = (a, b) => fp[b] - fp[a] === 0;
  const noEmpty = (a, b) => zp[b] - zp[a] === 0;
  function rec(i, pos) {
    if (out.length > cap || ++steps > 200000) return;
    if (i === k) {
      // pos is one past the last block's end plus its gap cell; the cells
      // from the last block's end (pos-1, or 0 when no block was placed)
      // on must hold no known-filled cell.
      const from = pos === 0 ? 0 : pos - 1;
      if (from >= n || noFill(from, n)) out.push(cur.slice());
      return;
    }
    const L = clues[i];
    const hi = n - minLen[i];
    for (let s = pos; s <= hi; s++) {
      if (out.length > cap || steps > 200000) return;
      if (!noFill(pos, s)) break; // a filled cell before s can never be covered
      if (!noEmpty(s, s + L)) continue;
      if (i + 1 < k && s + L < n && cells[s + L] === 1) continue; // gap cell filled
      for (let j = s; j < s + L; j++) cur[j] = 1;
      rec(i + 1, s + L + 1);
      for (let j = s; j < s + L; j++) cur[j] = 0;
    }
  }
  rec(0, 0);
  return out.length > cap ? null : out;
}

// Depth-first search; returns 1 solved, 0 budget exhausted (partial grid kept).
function search(puzzle, grid, ls) {
  const r = propagate(puzzle, grid, ls);
  if (r === 'contradiction' || r === 'budget') return 0;
  if (isSolved(grid)) return 1;
  // Branch on the most constrained line: enumerate placements of the lines
  // with the fewest unknown cells and take the one with the fewest
  // placements; each branch fixes a whole line at once.
  const { width: W, height: H, rows, cols } = puzzle;
  const lineBuf = new Int8Array(Math.max(W, H));
  let best = null; // [placements, isCol, index]
  // Count placements for every line with unknowns (O(k*n) each) and branch
  // on the globally most constrained one.
  for (let y = 0; y < H; y++) {
    let u = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === -1) u++;
    if (u === 0) continue;
    for (let x = 0; x < W; x++) lineBuf[x] = grid[y * W + x];
    const count = ls.countPlacements(W, rows[y], lineBuf, 64);
    if (count < 2 || count > 64) continue;
    if (best && count >= best[0].length) continue;
    const pls = enumeratePlacements(W, rows[y], lineBuf, 64);
    if (pls && pls.length >= 2) {
      best = [pls, 0, y];
      if (pls.length <= 2) break;
    }
    if (lineSolves > solveBudget) return 0;
  }
  for (let x = 0; x < W; x++) {
    let u = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === -1) u++;
    if (u === 0) continue;
    for (let y = 0; y < H; y++) lineBuf[y] = grid[y * W + x];
    const count = ls.countPlacements(H, cols[x], lineBuf, 64);
    if (count < 2 || count > 64) continue;
    if (best && count >= best[0].length) continue;
    const pls = enumeratePlacements(H, cols[x], lineBuf, 64);
    if (pls && pls.length >= 2) {
      best = [pls, 1, x];
      if (pls.length <= 2) break;
    }
    if (lineSolves > solveBudget) return 0;
  }
  if (best) {
    const [pls, isCol, idx] = best;
    for (const pl of pls) {
      const copy = grid.slice();
      if (isCol) for (let y = 0; y < H; y++) copy[y * W + idx] = pl[y];
      else for (let x = 0; x < W; x++) copy[idx * W + x] = pl[x];
      if (search(puzzle, copy, ls)) {
        grid.set(copy);
        return 1;
      }
      if (lineSolves > solveBudget) return 0;
    }
    return 0;
  }
  // Fallback: branch on a single cell of the most constrained line.
  const cell = pickCell(puzzle, grid);
  if (!cell) return 1;
  const [y, x] = cell;
  const idx = y * puzzle.width + x;
  for (const v of [1, 0]) {
    const copy = grid.slice();
    copy[idx] = v;
    if (search(puzzle, copy, ls)) {
      grid.set(copy);
      return 1;
    }
    if (lineSolves > solveBudget) return 0;
  }
  return 0;
}

function solvePuzzle(puzzle, budget) {
  const { width: W, height: H } = puzzle;
  const grid = new Int8Array(W * H).fill(-1);
  let maxK = 0, maxN = Math.max(W, H);
  for (const c of [...puzzle.rows, ...puzzle.cols]) if (c.length > maxK) maxK = c.length;
  const ls = new LineSolver(maxN, maxK);
  const savedBudget = solveBudget;
  solveBudget = budget;
  search(puzzle, grid, ls);
  solveBudget = savedBudget;
  return grid;
}

// ---------------------------------------------------------------------- main
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const ids = readdirSync(I).sort();
const puzzles = ids.map((id) => ({ id, puzzle: readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')) }));
// Budget the whole run by work: total line solves, split across instances in
// proportion to cell count (bigger puzzles get more). Deterministic.
const TOTAL_BUDGET = 450000;
const totalCells = puzzles.reduce((a, p) => a + p.puzzle.width * p.puzzle.height, 0);
for (const { id, puzzle } of puzzles) {
  const cells = puzzle.width * puzzle.height;
  const budget = Math.max(20000, Math.floor((TOTAL_BUDGET * cells) / totalCells));
  const start = lineSolves;
  const grid = solvePuzzle(puzzle, start + budget);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle.width, puzzle.height, grid));
}
