import { defineConfig } from 'vite';
import { readFile, stat } from 'node:fs/promises';
import { createReadStream } from 'node:fs';
import path from 'node:path';

const root = path.resolve(import.meta.dirname, '..');
const manifestFile = path.join(root, 'data/fold0-tb56/manifest.json');
const runs = { container: 'runs/tb56-container', resenc: 'runs/resenc-m-tb56-lps-fold0' };

const isFile = async file => Boolean((await stat(file).catch(() => null))?.isFile());

async function predictionFile(kind, id) {
  const run = path.join(root, runs[kind]);
  if (kind === 'resenc' && !await isFile(path.join(run, 'evaluation/summary.json'))) return;
  const file = path.join(run, 'predictions', `${id}.nii.gz`);
  if (await isFile(file)) return file;
}

export default defineConfig({
  // Relative paths, because GitHub Pages serves the site from a subfolder.
  base: './',
  build: { target: 'es2022' },
  plugins: [{
    name: 'local-topbrain-data',
    configureServer(server) {
      server.middlewares.use(async (req, res, next) => {
        const url = new URL(req.url, 'http://localhost');
        if (!url.pathname.startsWith('/api/')) return next();
        try {
          const manifest = JSON.parse(await readFile(manifestFile, 'utf8'));
          if (url.pathname === '/api/cases.json') {
            const cases = await Promise.all(manifest.cases.map(async c => {
              const availability = await Promise.all(Object.keys(runs).map(async kind => [
                kind, c.split === 'validation' && Boolean(await predictionFile(kind, c.id)),
              ]));
              return { id: c.id, modality: c.modality, split: c.split, ...Object.fromEntries(availability) };
            }));
            res.setHeader('Content-Type', 'application/json');
            res.setHeader('Cache-Control', 'no-store');
            return res.end(JSON.stringify(cases));
          }
          const match = url.pathname.match(/^\/api\/(\w+)\/(topcow_(?:ct|mr)_\d+)\.nii\.gz$/);
          if (!match) { res.statusCode = 404; return res.end(); }
          const [, kind, id] = match;
          const entry = manifest.cases.find(c => c.id === id);
          const isPrediction = Object.hasOwn(runs, kind);
          const known = isPrediction || kind === 'image' || kind === 'reference';
          if (!known || !entry || (isPrediction && entry.split !== 'validation')) {
            res.statusCode = 404; return res.end();
          }
          const file = isPrediction
            ? await predictionFile(kind, entry.id)
            : path.resolve(manifest.dataset_root, kind === 'image' ? entry.image : entry.label);
          if (!file) { res.statusCode = 404; return res.end(); }
          await stat(file);
          res.setHeader('Content-Type', 'application/octet-stream');
          res.setHeader('Cache-Control', 'no-store');
          createReadStream(file).on('error', () => res.destroy()).pipe(res);
        } catch (error) { res.statusCode = 500; res.end('Could not read the local dataset'); }
      });
    }
  }]
});
