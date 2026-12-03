/**
 * A unified line diff for `robutler files diff <project>:<path> <a> [<b>]`: hunks with three lines of context, `-` for
 * a line only in the first version, `+` for a line only in the second. A plain longest-common-subsequence table, so
 * it is bounded: past MAX_CELLS (about two thousand lines on each side) it says the files differ and gives the line
 * counts instead of spending seconds and memory on a diff nobody reads in a terminal.
 */

const MAX_CELLS = 4_000_000;
const CONTEXT = 3;

export function lineDiff(a: string, b: string, names: { from: string; to: string }): string[] {
  if (a === b) return [];
  const x = a.split('\n');
  const y = b.split('\n');
  // Common head and tail first: most edits touch a few lines of a long file.
  let pre = 0;
  while (pre < x.length && pre < y.length && x[pre] === y[pre]) pre++;
  let post = 0;
  while (post < x.length - pre && post < y.length - pre && x[x.length - 1 - post] === y[y.length - 1 - post]) post++;
  const xs = x.slice(pre, x.length - post);
  const ys = y.slice(pre, y.length - post);
  if ((xs.length + 1) * (ys.length + 1) > MAX_CELLS) {
    return [`--- ${names.from}`, `+++ ${names.to}`, `files differ (${x.length} and ${y.length} lines; too large to show line by line)`];
  }
  const n = xs.length;
  const m = ys.length;
  const t = new Uint32Array((n + 1) * (m + 1));
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m - 1; j >= 0; j--) {
      t[i * (m + 1) + j] = xs[i] === ys[j] ? t[(i + 1) * (m + 1) + j + 1] + 1 : Math.max(t[(i + 1) * (m + 1) + j], t[i * (m + 1) + j + 1]);
    }
  }
  // The edit script over the whole file: [op, line in a (1-based), line in b, text].
  const ops: Array<[' ' | '-' | '+', number, number, string]> = [];
  for (let k = 0; k < pre; k++) ops.push([' ', k + 1, k + 1, x[k]]);
  let i = 0;
  let j = 0;
  while (i < n || j < m) {
    if (i < n && j < m && xs[i] === ys[j]) {
      ops.push([' ', pre + i + 1, pre + j + 1, xs[i]]);
      i++;
      j++;
    } else if (j < m && (i === n || t[i * (m + 1) + j + 1] > t[(i + 1) * (m + 1) + j])) {
      ops.push(['+', pre + i + 1, pre + j + 1, ys[j]]);
      j++;
    } else {
      ops.push(['-', pre + i + 1, pre + j + 1, xs[i]]);
      i++;
    }
  }
  for (let k = 0; k < post; k++) ops.push([' ', x.length - post + k + 1, y.length - post + k + 1, x[x.length - post + k]]);

  const out = [`--- ${names.from}`, `+++ ${names.to}`];
  let k = 0;
  while (k < ops.length) {
    if (ops[k][0] === ' ') {
      k++;
      continue;
    }
    const start = Math.max(0, k - CONTEXT);
    let end = k;
    // Extend while the next change is within twice the context.
    for (;;) {
      while (end < ops.length && ops[end][0] !== ' ') end++;
      let gap = end;
      while (gap < ops.length && ops[gap][0] === ' ' && gap - end < 2 * CONTEXT) gap++;
      if (gap < ops.length && ops[gap][0] !== ' ') end = gap;
      else break;
    }
    end = Math.min(ops.length, end + CONTEXT);
    const hunk = ops.slice(start, end);
    const aStart = hunk.find((o) => o[0] !== '+')?.[1] ?? hunk[0][1];
    const bStart = hunk.find((o) => o[0] !== '-')?.[2] ?? hunk[0][2];
    const aLen = hunk.filter((o) => o[0] !== '+').length;
    const bLen = hunk.filter((o) => o[0] !== '-').length;
    out.push(`@@ -${aLen ? aStart : aStart - 1},${aLen} +${bLen ? bStart : bStart - 1},${bLen} @@`);
    for (const o of hunk) out.push(`${o[0]}${o[3]}`);
    k = end;
  }
  return out;
}
