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

const reports = '../docs/benchmarks';
const matrixPage = readFileSync('src/content/docs/benchmarks/dense-matrix.md', 'utf8');
const cells = (row) => row.split('|').slice(1, -1).map((field) => field.trim());
function reportRow(report, heading, label) {
  const row = table(report, heading).map(cells).find(([first]) => first === label);
  assert(row, `Model report is missing the ${label} row`);
  return row;
}

const absoluteRows = table(matrixPage, absoluteHeading).map(cells);
const percentRows = table(matrixPage, percentHeading).map(cells);
const matrixRows = new Map();
assert.equal(absoluteRows.length, percentRows.length, 'Dense matrix tables cover different models');
const linkedReports = new Set();
for (const [index, [link, evidence, ...metrics]] of percentRows.entries()) {
  const match = link.match(/^\[([^\]]+)\]\(\.\.\/models\/([a-z0-9.-]+)\/\)$/);
  assert(match, `Missing model report link: ${link}`);
  const [, name, slug] = match;
  assert(!linkedReports.has(slug), `Duplicate model report link: ${slug}`);
  linkedReports.add(slug);
  const report = readFileSync(join(reports, `${slug}.md`), 'utf8');
  const baseline = report.split(/^## Crossover baseline$/m)[1]?.split(/^(?:## |<\/details>)/m)[0];
  assert(baseline, `Missing crossover baseline for ${name}`);
  const workload = '| Workload | Stock tok/s';
  const pp = reportRow(baseline, workload, '`pp2048`');
  const tg = reportRow(baseline, workload, '`tg128`');
  const hybrid = reportRow(baseline, '| Mode | Peak PSS', 'Hybrid');
  assert.deepEqual(metrics, [pp[5], pp[6], tg[5], hybrid[4]], `Percentage matrix differs for ${name}`);
  assert.deepEqual(absoluteRows[index], [
    name, `${pp[1]} / ${pp[2]}`, `${pp[3]} / ${pp[4]}`, `${tg[1]} / ${tg[2]}`,
  ], `Absolute matrix differs for ${name}`);
  matrixRows.set(name, [name, evidence, ...metrics]);
}

const v09Heading = '| Model | Catalog | `pp512` Δ';
const stripLink = (cell) => cell.replace(/\[([^\]]+)\]\([^)]+\)/g, '$1');
const v09MatrixRows = new Map();
for (const row of table(matrixPage, v09Heading)) {
  const fields = cells(row);
  const [link] = fields;
  const match = link.match(/\]\(\.\.\/models\/([a-z0-9.-]+)\/\)/);
  assert(match, `Missing v0.9.0 model report link: ${link}`);
  const slug = match[1];
  assert(existsSync(join(dist, 'benchmarks', 'models', slug, 'index.html')), `v0.9.0 model report not built: ${slug}`);
  v09MatrixRows.set(stripLink(link), [stripLink(link), ...fields.slice(1, -1)]);
}

const readmeV09 = table(readFileSync('../README.md', 'utf8'), v09Heading);
assert(readmeV09.length > 0, 'README v0.9.0 dense table is missing');
for (const row of readmeV09) {
  const fields = cells(row);
  assert.deepEqual(fields, v09MatrixRows.get(fields[0]), `README v0.9.0 row differs from dense-matrix.md: ${row}`);
}

const indexHtml = readFileSync(join(dist, 'index.html'), 'utf8');
const titleMatch = indexHtml.match(/<title>([^<]+)<\/title>/);
assert(titleMatch && titleMatch[1].trim() !== 'ggml-xdna | ggml-xdna', `Duplicate landing page <title>: ${titleMatch?.[1]}`);
assert(/<meta[^>]+property="og:image"[^>]+content="[^"]*og-image\.png"/.test(indexHtml), 'Missing og:image meta tag on landing page');
assert(existsSync(join(dist, 'og-image.png')), 'Missing dist/og-image.png');
assert(existsSync(join(dist, 'images', 'benchmark-chart.svg')), 'Missing dist/images/benchmark-chart.svg');
assert(existsSync(join(dist, 'images', 'architecture-dmabuf.svg')), 'Missing dist/images/architecture-dmabuf.svg');

for (const filename of readdirSync(reports)) {
  if (filename === 'README.md' || filename.startsWith('_') || !filename.endsWith('.md')) continue;
  const text = readFileSync(join(reports, filename), 'utf8');
  assert(!/\.cache\/ggml-xdna\/(?:wp\d+-evidence|benchmarks|kernels)/.test(text), `Local author path leaked in docs/benchmarks/${filename}`);
  const slug = filename.slice(0, -3);
  assert(existsSync(join(dist, 'benchmarks', 'models', slug, 'index.html')), `Model report not built: ${filename}`);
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
console.log(`Verified ${checked} local links, Pagefind, and ${matrixRows.size} benchmark rows against model reports.`);
