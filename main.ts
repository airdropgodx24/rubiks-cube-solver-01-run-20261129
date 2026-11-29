// Rubik's Cube solver: Kociemba's two-phase algorithm, written from scratch.
// Phase 1 drives twist, flip and UD-slice coordinates to zero (subgroup G1);
// phase 2 solves inside G1 with the 10 moves that preserve it. Search is IDA*
// with BFS pruning tables, budgeted by node count only (deterministic).
// Cubie move tables are derived at startup from 3D geometry: every facelet
// gets a position and a normal, face turns rotate a layer, and the cubie
// permutations are read back off the resulting facelet permutations.
import { readFileSync, writeFileSync, readdirSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const FACES = 'URFDLB';

// ---------- 3D geometry: facelet positions and normals ----------
// Axes: x right, y up, z toward F. Facelet index = face*9 + row*3 + col,
// faces in order U,R,F,D,L,B, each face read as seen from outside.
function faceletGeom() {
  const pos = [], nor = [];
  const push = (p, n) => { pos.push(p); nor.push(n); };
  // U (y=+1): rows from B side to F side, cols from L to R
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) push([c - 1, 1, r - 1], [0, 1, 0]);
  // R (x=+1): rows U to D, cols from F side to B side
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) push([1, 1 - r, 1 - c], [1, 0, 0]);
  // F (z=+1): rows U to D, cols L to R
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) push([c - 1, 1 - r, 1], [0, 0, 1]);
  // D (y=-1): rows from F side to B side, cols L to R
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) push([c - 1, -1, 1 - r], [0, -1, 0]);
  // L (x=-1): rows U to D, cols from B side to F side
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) push([-1, 1 - r, c - 1], [-1, 0, 0]);
  // B (z=-1): rows U to D, cols from R side to L side
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) push([1 - c, 1 - r, -1], [0, 0, -1]);
  return { pos, nor };
}
const GEOM = faceletGeom();
const key3 = (p, n) => p.join(',') + '|' + n.join(',');
const FACELET_AT = new Map();
for (let i = 0; i < 54; i++) FACELET_AT.set(key3(GEOM.pos[i], GEOM.nor[i]), i);

// Rotate vector v by -90 degrees (clockwise seen from the tip of axis a)
// about coordinate axis a (0=x,1=y,2=z), s = +1 for +axis, -1 for -axis.
function rotVec(v, axis, s) {
  // clockwise as seen looking at the face = -90 about outward normal.
  // For outward normal +axis that is -90 about +axis; for -axis, +90 about +axis.
  const out = v.slice();
  const i = (axis + 1) % 3, j = (axis + 2) % 3;
  // +90 about +axis (right-hand rule): (vi,vj) -> (-vj, vi) when (axis,i,j) cyclic
  // cyclic order x->y->z->x, so rotation about axis sends i to j.
  if (s > 0) { out[i] = v[j]; out[j] = -v[i]; }   // -90 about +axis
  else { out[i] = -v[j]; out[j] = v[i]; }          // +90 about +axis
  return out;
}
// Face turns: [axis, sign of outward normal, layer coordinate value]
const TURN_DEF = [
  [1, 1, 1],   // U
  [0, 1, 1],   // R
  [2, 1, 1],   // F
  [1, -1, -1], // D
  [0, -1, -1], // L
  [2, -1, -1], // B
];
function faceletPerm(face) {
  const [axis, s, layer] = TURN_DEF[face];
  const perm = new Array(54); // perm[newIndex] = oldIndex (sticker moves old->new)
  for (let i = 0; i < 54; i++) {
    let p = GEOM.pos[i], n = GEOM.nor[i];
    if (p[axis] === layer) { p = rotVec(p, axis, s); n = rotVec(n, axis, s); }
    perm[FACELET_AT.get(key3(p, n))] = i;
  }
  return perm;
}
const FACELET_PERMS = [0, 1, 2, 3, 4, 5].map(faceletPerm);

// ---------- Cubies from geometry ----------
// Corners in order URF,UFL,ULB,UBR,DFR,DLF,DBL,DRB; each listed with its
// U/D facelet first. Edges UR,UF,UL,UB,DR,DF,DL,DB,FR,FL,BL,BR with the
// U/D (or F/B for slice edges) facelet first.
const CORNER_DEFS = [
  [[1, 1, 1], ['U', 'R', 'F']], [[-1, 1, 1], ['U', 'F', 'L']],
  [[-1, 1, -1], ['U', 'L', 'B']], [[1, 1, -1], ['U', 'B', 'R']],
  [[1, -1, 1], ['D', 'F', 'R']], [[-1, -1, 1], ['D', 'L', 'F']],
  [[-1, -1, -1], ['D', 'B', 'L']], [[1, -1, -1], ['D', 'R', 'B']],
];
const EDGE_DEFS = [
  [[1, 1, 0], ['U', 'R']], [[0, 1, 1], ['U', 'F']], [[-1, 1, 0], ['U', 'L']], [[0, 1, -1], ['U', 'B']],
  [[1, -1, 0], ['D', 'R']], [[0, -1, 1], ['D', 'F']], [[-1, -1, 0], ['D', 'L']], [[0, -1, -1], ['D', 'B']],
  [[1, 0, 1], ['F', 'R']], [[-1, 0, 1], ['F', 'L']], [[-1, 0, -1], ['B', 'L']], [[1, 0, -1], ['B', 'R']],
];
const NORMAL_OF = { U: [0, 1, 0], D: [0, -1, 0], R: [1, 0, 0], L: [-1, 0, 0], F: [0, 0, 1], B: [0, 0, -1] };
const CORNER_FACELET = CORNER_DEFS.map(([p, fs]) => fs.map((f) => FACELET_AT.get(key3(p, NORMAL_OF[f]))));
const EDGE_FACELET = EDGE_DEFS.map(([p, fs]) => fs.map((f) => FACELET_AT.get(key3(p, NORMAL_OF[f]))));
const CORNER_COLOR = CORNER_DEFS.map(([, fs]) => fs.join(''));
const EDGE_COLOR = EDGE_DEFS.map(([, fs]) => fs.join(''));

function solvedFacelets() {
  let s = '';
  for (const f of FACES) s += f.repeat(9);
  return s;
}
function applyFaceletPerm(s, perm) {
  const out = new Array(54);
  for (let i = 0; i < 54; i++) out[i] = s[perm[i]];
  return out.join('');
}
// Parse a facelet string into cubie form {cp,co,ep,eo}; null if invalid.
function parseCube(s) {
  if (typeof s !== 'string' || s.length !== 54) return null;
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  const seenC = new Set(), seenE = new Set();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const a = s[CORNER_FACELET[i][ori]];
    const b = s[CORNER_FACELET[i][(ori + 1) % 3]];
    const c = s[CORNER_FACELET[i][(ori + 2) % 3]];
    const j = CORNER_COLOR.indexOf(a + b + c);
    if (j < 0 || seenC.has(j)) return null;
    seenC.add(j); cp[i] = j; co[i] = ori;
  }
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]], b = s[EDGE_FACELET[i][1]];
    let j = EDGE_COLOR.indexOf(a + b), o = 0;
    if (j < 0) { j = EDGE_COLOR.indexOf(b + a); o = 1; }
    if (j < 0 || seenE.has(j)) return null;
    seenE.add(j); ep[i] = j; eo[i] = o;
  }
  return { cp, co, ep, eo };
}
// Cubie multiplication: (a * b)[to] takes cubie a.cp[b.cp[to]] etc.
function multiply(a, b) {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let to = 0; to < 8; to++) { const f = b.cp[to]; cp[to] = a.cp[f]; co[to] = (a.co[f] + b.co[to]) % 3; }
  for (let to = 0; to < 12; to++) { const f = b.ep[to]; ep[to] = a.ep[f]; eo[to] = (a.eo[f] + b.eo[to]) % 2; }
  return { cp, co, ep, eo };
}
const IDENTITY = { cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] };
// Derive the 6 basic cubie moves from the facelet permutations.
const BASIC = FACELET_PERMS.map((perm) => parseCube(applyFaceletPerm(solvedFacelets(), perm)));
// All 18 moves: move m = face*3 + power (0 quarter, 1 half, 2 counter-quarter).
const MOVES = [];
for (let f = 0; f < 6; f++) {
  let cur = IDENTITY;
  for (let p = 0; p < 3; p++) { cur = multiply(cur, BASIC[f]); MOVES.push(cur); }
}
function applyMoves(cube, moves) {
  let cur = cube;
  for (const m of moves) cur = multiply(cur, MOVES[m]);
  return cur;
}
// Allocation-light version for the hot phase1->phase2 transition.
function applyMovesFast(cube, moves) {
  let cp = Int8Array.from(cube.cp), co = Int8Array.from(cube.co);
  let ep = Int8Array.from(cube.ep), eo = Int8Array.from(cube.eo);
  const ncp = new Int8Array(8), nco = new Int8Array(8), nep = new Int8Array(12), neo = new Int8Array(12);
  for (const m of moves) {
    const mv = MOVES[m];
    for (let to = 0; to < 8; to++) { const f = mv.cp[to]; ncp[to] = cp[f]; nco[to] = (co[f] + mv.co[to]) % 3; }
    for (let to = 0; to < 12; to++) { const f = mv.ep[to]; nep[to] = ep[f]; neo[to] = (eo[f] + mv.eo[to]) % 2; }
    cp.set(ncp); co.set(nco); ep.set(nep); eo.set(neo);
  }
  return { cp: Array.from(cp), co: Array.from(co), ep: Array.from(ep), eo: Array.from(eo) };
}
function inverseCube(c) {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) { cp[c.cp[i]] = i; co[c.cp[i]] = (3 - c.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { ep[c.ep[i]] = i; eo[c.ep[i]] = c.eo[i]; }
  return { cp, co, ep, eo };
}
function isSolvedCubie(c) {
  for (let i = 0; i < 8; i++) if (c.cp[i] !== i || c.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (c.ep[i] !== i || c.eo[i] !== 0) return false;
  return true;
}

// ---------- Coordinates ----------
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320, 362880, 3628800, 39916800, 479001600];
const BINOM = [];
for (let n = 0; n <= 12; n++) { BINOM.push([]); for (let k = 0; k <= 12; k++) BINOM[n].push(k > n ? 0 : Math.round(FACT[n] / (FACT[k] * FACT[n - k]))); }
function twistOf(c) { let t = 0; for (let i = 0; i < 7; i++) t = t * 3 + c.co[i]; return t; }
function flipOf(c) { let t = 0; for (let i = 0; i < 11; i++) t = t * 2 + c.eo[i]; return t; }
function sliceOf(c) {
  const pos = [];
  for (let i = 0; i < 12; i++) if (c.ep[i] >= 8) pos.push(i);
  // rank of the 4 positions, mapped so the solved slice {8,9,10,11} is 0
  const rank = BINOM[pos[0]][1] + BINOM[pos[1]][2] + BINOM[pos[2]][3] + BINOM[pos[3]][4];
  return 494 - rank;
}
function permRank(p) {
  let r = 0;
  for (let i = 0; i < p.length; i++) { let cnt = 0; for (let j = i + 1; j < p.length; j++) if (p[j] < p[i]) cnt++; r += cnt * FACT[p.length - 1 - i]; }
  return r;
}
function cornerPermOf(c) { return permRank(c.cp); }
function udEdgePermOf(c) { return permRank(c.ep.slice(0, 8)); }
function slicePermOf(c) { return permRank(c.ep.slice(8).map((e) => e - 8)); }
function permUnrank(r, n) {
  const avail = Array.from({ length: n }, (_, i) => i);
  const out = [];
  for (let i = n - 1; i >= 0; i--) { const k = Math.floor(r / FACT[i]); r -= k * FACT[i]; out.push(avail.splice(k, 1)[0]); }
  return out;
}
function cubeFromTwist(t) {
  const co = new Array(8).fill(0); let sum = 0;
  for (let i = 6; i >= 0; i--) { co[i] = t % 3; sum += co[i]; t = Math.floor(t / 3); }
  co[7] = (3 - (sum % 3)) % 3;
  return { cp: IDENTITY.cp.slice(), co, ep: IDENTITY.ep.slice(), eo: IDENTITY.eo.slice() };
}
function cubeFromFlip(t) {
  const eo = new Array(12).fill(0); let sum = 0;
  for (let i = 10; i >= 0; i--) { eo[i] = t % 2; sum += eo[i]; t = Math.floor(t / 2); }
  eo[11] = sum % 2;
  return { cp: IDENTITY.cp.slice(), co: IDENTITY.co.slice(), ep: IDENTITY.ep.slice(), eo };
}
function cubeFromSlice(s) {
  const rank = 494 - s;
  // unrank combination: find p3>p2>p1>p0 with BINOM[p0][1]+BINOM[p1][2]+BINOM[p2][3]+BINOM[p3][4]=rank
  let r = rank; const pos = [0, 0, 0, 0];
  for (let k = 4; k >= 1; k--) {
    let p = k - 1;
    while (BINOM[p + 1][k] <= r) p++;
    pos[k - 1] = p; r -= BINOM[p][k];
  }
  const ep = new Array(12).fill(-1);
  pos.forEach((p, idx) => { ep[p] = 8 + idx; });
  let nxt = 0;
  for (let i = 0; i < 12; i++) if (ep[i] < 0) ep[i] = nxt++;
  return { cp: IDENTITY.cp.slice(), co: IDENTITY.co.slice(), ep, eo: IDENTITY.eo.slice() };
}
function cubeFromCornerPerm(r) {
  return { cp: permUnrank(r, 8), co: IDENTITY.co.slice(), ep: IDENTITY.ep.slice(), eo: IDENTITY.eo.slice() };
}
function cubeFromUDEdgePerm(r) {
  const ep = permUnrank(r, 8).concat([8, 9, 10, 11]);
  return { cp: IDENTITY.cp.slice(), co: IDENTITY.co.slice(), ep, eo: IDENTITY.eo.slice() };
}
function cubeFromSlicePerm(r) {
  const ep = [0, 1, 2, 3, 4, 5, 6, 7].concat(permUnrank(r, 4).map((e) => e + 8));
  return { cp: IDENTITY.cp.slice(), co: IDENTITY.co.slice(), ep, eo: IDENTITY.eo.slice() };
}

// ---------- Move tables ----------
function buildMoveTable(size, decode, encode, moves) {
  const tab = new Int32Array(size * moves.length);
  for (let c = 0; c < size; c++) {
    const cube = decode(c);
    for (let mi = 0; mi < moves.length; mi++) tab[c * moves.length + mi] = encode(multiply(cube, MOVES[moves[mi]]));
  }
  return tab;
}
const ALL_MOVES = Array.from({ length: 18 }, (_, i) => i);
const PHASE2_MOVES = [0, 1, 2, 9, 10, 11, 4, 7, 13, 16]; // U,U2,U',D,D2,D',R2,F2,L2,B2
const twistMove = buildMoveTable(2187, cubeFromTwist, twistOf, ALL_MOVES);
const flipMove = buildMoveTable(2048, cubeFromFlip, flipOf, ALL_MOVES);
const sliceMove = buildMoveTable(495, cubeFromSlice, sliceOf, ALL_MOVES);
const cornerMove = buildMoveTable(40320, cubeFromCornerPerm, cornerPermOf, PHASE2_MOVES);
const udEdgeMove = buildMoveTable(40320, cubeFromUDEdgePerm, udEdgePermOf, PHASE2_MOVES);
const slicePermMove = buildMoveTable(24, cubeFromSlicePerm, slicePermOf, PHASE2_MOVES);

// ---------- Pruning tables (BFS from solved) ----------
function buildPrune(sizeA, sizeB, tabA, tabB, nMoves) {
  const dist = new Uint8Array(sizeA * sizeB).fill(255);
  const queue = new Int32Array(sizeA * sizeB);
  let head = 0, tail = 0;
  dist[0] = 0; queue[tail++] = 0;
  while (head < tail) {
    const cur = queue[head++];
    const a = Math.floor(cur / sizeB), b = cur % sizeB;
    const d = dist[cur] + 1;
    for (let m = 0; m < nMoves; m++) {
      const na = tabA[a * nMoves + m], nb = tabB[b * nMoves + m];
      const idx = na * sizeB + nb;
      if (dist[idx] === 255) { dist[idx] = d; queue[tail++] = idx; }
    }
  }
  return dist;
}
const pruneTwistSlice = buildPrune(2187, 495, twistMove, sliceMove, 18);
const pruneFlipSlice = buildPrune(2048, 495, flipMove, sliceMove, 18);
const pruneCornerSlice = buildPrune(40320, 24, cornerMove, slicePermMove, 10);
const pruneUDEdgeSlice = buildPrune(40320, 24, udEdgeMove, slicePermMove, 10);

// ---------- Search ----------
const OPPOSITE = [3, 4, 5, 0, 1, 2]; // U<->D, R<->L, F<->B in URFDLB order
let nodes = 0;
let nodeBudget = 0;
let bestSolution = null;

function phase2DFS(corner, udEdge, slicePerm, depth, bound, prevFace, path) {
  nodes++;
  if (nodes > nodeBudget) return false;
  if (corner === 0 && udEdge === 0 && slicePerm === 0) {
    bestSolution = path.slice();
    return true;
  }
  if (depth >= bound) return false;
  const h = Math.max(pruneCornerSlice[corner * 24 + slicePerm], pruneUDEdgeSlice[udEdge * 24 + slicePerm]);
  if (depth + h > bound) return false;
  for (let mi = 0; mi < 10; mi++) {
    const m = PHASE2_MOVES[mi];
    const face = Math.floor(m / 3);
    if (face === prevFace) continue;
    if (prevFace >= 0 && face === OPPOSITE[prevFace] && face < prevFace) continue;
    path.push(m);
    const found = phase2DFS(cornerMove[corner * 10 + mi], udEdgeMove[udEdge * 10 + mi], slicePermMove[slicePerm * 10 + mi], depth + 1, bound, face, path);
    path.pop();
    if (found) return true;
    if (nodes > nodeBudget) return false;
  }
  return false;
}

function tryPhase2(cube, phase1Moves, maxTotal) {
  const after = applyMovesFast(cube, phase1Moves);
  const corner = cornerPermOf(after), udEdge = udEdgePermOf(after), slicePerm = slicePermOf(after);
  const bound = maxTotal - phase1Moves.length;
  if (bound < 0) return;
  const prevFace = phase1Moves.length ? Math.floor(phase1Moves[phase1Moves.length - 1] / 3) : -1;
  const saved = bestSolution;
  bestSolution = null;
  const path = [];
  // iterative deepening on phase-2 depth so the first hit is shortest for this phase 1
  const h0 = Math.max(pruneCornerSlice[corner * 24 + slicePerm], pruneUDEdgeSlice[udEdge * 24 + slicePerm]);
  for (let b = h0; b <= bound; b++) {
    if (phase2DFS(corner, udEdge, slicePerm, 0, b, prevFace, path)) break;
    if (nodes > nodeBudget) break;
  }
  if (bestSolution) {
    const total = phase1Moves.concat(bestSolution);
    if (!saved || total.length < saved.length) bestSolution = total;
    else bestSolution = saved;
  } else {
    bestSolution = saved;
  }
}

function phase1DFS(cube, twist, flip, slice, depth, bound, prevFace, path) {
  nodes++;
  if (nodes > nodeBudget) return;
  if (depth === bound) {
    if (twist === 0 && flip === 0 && slice === 0) {
      const maxTotal = bestSolution ? bestSolution.length - 1 : 30;
      if (path.length < maxTotal) tryPhase2(cube, path, maxTotal);
    }
    return;
  }
  const h = Math.max(pruneTwistSlice[twist * 495 + slice], pruneFlipSlice[flip * 495 + slice]);
  if (depth + h > bound) return;
  for (let m = 0; m < 18; m++) {
    const face = Math.floor(m / 3);
    if (face === prevFace) continue;
    if (prevFace >= 0 && face === OPPOSITE[prevFace] && face < prevFace) continue;
    path.push(m);
    phase1DFS(cube, twistMove[twist * 18 + m], flipMove[flip * 18 + m], sliceMove[slice * 18 + m], depth + 1, bound, face, path);
    path.pop();
    if (nodes > nodeBudget) return;
    // if best possible total can no longer beat current best, stop deepening handled by caller
  }
}

function solveCube(cube, budget) {
  nodes = 0;
  nodeBudget = budget;
  bestSolution = null;
  if (isSolvedCubie(cube)) return [];
  const twist = twistOf(cube), flip = flipOf(cube), slice = sliceOf(cube);
  const h0 = Math.max(pruneTwistSlice[twist * 495 + slice], pruneFlipSlice[flip * 495 + slice]);
  for (let bound = h0; bound <= 12; bound++) {
    if (bestSolution && bound >= bestSolution.length) break;
    phase1DFS(cube, twist, flip, slice, 0, bound, -1, []);
    if (nodes > nodeBudget) break;
  }
  return bestSolution;
}

function invertMoves(moves) {
  return moves.slice().reverse().map((m) => {
    const face = Math.floor(m / 3), p = m % 3;
    return face * 3 + (p === 1 ? 1 : 2 - p);
  });
}
function simplify(moves) {
  const out = [];
  for (const m of moves) {
    const face = Math.floor(m / 3), p = m % 3;
    if (out.length && Math.floor(out[out.length - 1] / 3) === face) {
      const prev = out.pop();
      const sum = (prev % 3) + 1 + p + 1; // quarter turns
      const mod = sum % 4;
      if (mod !== 0) out.push(face * 3 + (mod - 1));
    } else out.push(m);
  }
  return out;
}
const moveName = (m) => FACES[Math.floor(m / 3)] + ['', '2', "'"][m % 3];

// ---------- Whole-cube rotations (axis variants) ----------
// Rotating the whole cube changes which physical axis plays the UD role in
// phase 1, giving independent searches. A move on the rotated cube maps back
// to the original face whose normal rotates into the moved face's normal.
function rotationPerm(axis, s) {
  const perm = new Array(54);
  for (let i = 0; i < 54; i++) {
    const p = rotVec(GEOM.pos[i], axis, s);
    const n = rotVec(GEOM.nor[i], axis, s);
    perm[FACELET_AT.get(key3(p, n))] = i;
  }
  return perm;
}
function faceMapFor(axis, s) {
  const map = [];
  for (let f = 0; f < 6; f++) {
    const orig = rotVec(NORMAL_OF[FACES[f]], axis, -s);
    map.push(FACES.split('').findIndex((ch) => NORMAL_OF[ch].join(',') === orig.join(',')));
  }
  return map;
}
function letterMapFor(axis, s) {
  // After rotating sticker positions by R, rename each colour letter to the
  // face its old face rotated into, so centres stay correct.
  const map = [];
  for (let f = 0; f < 6; f++) {
    const rotated = rotVec(NORMAL_OF[FACES[f]], axis, s);
    map.push(FACES.split('').findIndex((ch) => NORMAL_OF[ch].join(',') === rotated.join(',')));
  }
  return map;
}
const ROTATIONS = [
  { perm: null, map: [0, 1, 2, 3, 4, 5], letters: null },
  { perm: rotationPerm(0, 1), map: faceMapFor(0, 1), letters: letterMapFor(0, 1) }, // about x: F/B axis becomes UD
  { perm: rotationPerm(2, 1), map: faceMapFor(2, 1), letters: letterMapFor(2, 1) }, // about z: R/L axis becomes UD
];
function mapMoves(moves, map) {
  return moves.map((m) => map[Math.floor(m / 3)] * 3 + (m % 3));
}

// Per-cube node budget, shared across axis/inverse attempts. Tuned by benchmark.
const BUDGET_PER_CUBE = 48000000;
const BUDGET_PER_ATTEMPT = 10000000;

function solveFacelets(s) {
  const cube = parseCube(s.trim());
  if (!cube) return [];
  if (isSolvedCubie(cube)) return [];
  let best = null;
  let spent = 0;
  const consider = (cand) => {
    if (!cand) return;
    const simp = simplify(cand);
    if (!isSolvedCubie(applyMoves(cube, simp))) return; // safety net
    if (!best || simp.length < best.length) best = simp;
  };
  for (const rot of ROTATIONS) {
    if (best && best.length <= 14) break;
    let rs = s.trim();
    if (rot.perm) {
      rs = applyFaceletPerm(rs, rot.perm).split('').map((ch) => FACES[rot.letters[FACES.indexOf(ch)]]).join('');
    }
    const rc = parseCube(rs);
    if (!rc) continue;
    const sol = solveCube(rc, Math.min(BUDGET_PER_ATTEMPT, BUDGET_PER_CUBE - spent));
    spent += nodes;
    consider(sol ? mapMoves(sol, rot.map) : null);
    if (best && best.length <= 14) break;
    if (spent >= BUDGET_PER_CUBE) break;
    const invSol = solveCube(inverseCube(rc), Math.min(BUDGET_PER_ATTEMPT, BUDGET_PER_CUBE - spent));
    spent += nodes;
    consider(invSol ? mapMoves(invertMoves(invSol), rot.map) : null);
    if (spent >= BUDGET_PER_CUBE) break;
  }
  return best ?? [];
}

// ---------- Main ----------
const ids = readdirSync(I).sort();
for (const id of ids) {
  let text = '';
  try { text = readFileSync(join(I, id, 'cube.txt'), 'utf8'); } catch { text = ''; }
  const sol = text ? solveFacelets(text) : [];
  const dir = join(O, id);
  mkdirSync(dir, { recursive: true });
  writeFileSync(join(dir, 'solution.txt'), sol.map(moveName).join(' ') + '\n');
}
