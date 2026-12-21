import assert from 'node:assert/strict';
import { existsSync, readFileSync, readdirSync, statSync } from 'node:fs';
import { join, relative, resolve } from 'node:path';

const dist = resolve('dist');
const base = (process.env.ASTRO_BASE || '/ggml-xdna').replace(/\/$/, '');
const site = new URL(process.env.ASTRO_SITE || 'https://jeff-roche.github.io');

function* htmlFiles(dir) {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const pathname = join(dir, entry.name);
    if (entry.isDirectory()) yield* htmlFiles(pathname);
    else if (pathname.endsWith('.html')) yield pathname;
  }
}

const percentHeading = '| Model | Evidence | `pp2048` throughput';
const absoluteHeading = '| Model | `pp2048` tok/s';
function table(text, heading) {
  const lines = text.split('\n');
  const start = lines.findIndex((line) => line.startsWith(heading));
  assert(start !== -1, 'Dense matrix missing');
  const end = lines.findIndex((line, index) => index > start && !line.startsWith('|'));
  return lines.slice(start, end < 0 ? undefined : end).slice(2);
}

const report = readFileSync('../test-results/report-wp13.md', 'utf8');
const matrixPage = readFileSync('src/content/docs/benchmarks/dense-matrix.md', 'utf8');
for (const heading of [percentHeading, absoluteHeading]) {
  const expected = table(report, heading);
  assert.equal(expected.length, 15);
  assert.deepEqual(table(matrixPage, heading), expected);
}
const reportRows = table(report, percentHeading);
for (const row of table(readFileSync('../README.md', 'utf8'), percentHeading)) {
  assert(reportRows.includes(row), `README row differs from WP-13: ${row}`);
}

let checked = 0;
for (const pathname of htmlFiles(dist)) {
  const route = '/' + relative(dist, pathname).replace(/index\.html$/, '');
  const page = new URL(base + route, site);
  const html = readFileSync(pathname, 'utf8');
  for (const [, href] of html.matchAll(/\bhref="([^"]+)"/g)) {
    const target = new URL(href, page);
    if (target.origin !== site.origin) continue;
    assert(target.pathname === base || target.pathname.startsWith(`${base}/`),
           `${pathname}: link escapes the Pages prefix: ${href}`);
    let file = join(dist, decodeURIComponent(target.pathname.slice(base.length)).replace(/\/$/, ''));
    if (file === join(dist, '404')) file = join(dist, '404.html');
    else if (!existsSync(file) || statSync(file).isDirectory()) file = join(file, 'index.html');
    assert(existsSync(file), `${pathname}: missing internal link ${href}`);
    if (target.hash && /\.html$/.test(file)) {
      const id = decodeURIComponent(target.hash.slice(1));
      assert(readFileSync(file, 'utf8').includes(`id="${id}"`), `${pathname}: missing anchor ${href}`);
    }
    checked++;
  }
}
assert(existsSync(join(dist, 'pagefind', 'pagefind.js')), 'Pagefind index is missing');
console.log(`Verified ${checked} local links, Pagefind, and WP-13 benchmark rows.`);
