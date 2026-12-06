import { defineConfig } from 'vite';
import { readFile, stat } from 'node:fs/promises';
import { createReadStream } from 'node:fs';
import path from 'node:path';

const root = path.resolve(import.meta.dirname, '..');
const manifestPath = path.join(root, 'data/fold0/manifest.json');
const predictionRuns = {
  prediction: ['runs/baselines/fold0', 'runs/fold0'],
  balanced: ['runs/baselines/fold0-balanced', 'runs/fold0-balanced'],
  resenc: ['runs/resenc-m-fold0/stopped-evaluation/latest', 'runs/resenc-m-fold0'],
};

async function predictionFile(kind, id) {
  for (const run of predictionRuns[kind]) {
    if (kind === 'resenc' && !await stat(path.join(root, run, 'evaluation/summary.json')).catch(() => null)) {
      continue;
    }
    const file = path.join(root, run, 'predictions', `${id}.nii.gz`);
    if ((await stat(file).catch(() => null))?.isFile()) return file;
  }
}

export default defineConfig({
  plugins: [{
    name: 'local-topbrain-data',
    configureServer(server) {
      server.middlewares.use(async (req, res, next) => {
        const url = new URL(req.url, 'http://localhost');
        if (!url.pathname.startsWith('/api/')) return next();
        try {
          const manifest = JSON.parse(await readFile(manifestPath, 'utf8'));
          if (url.pathname === '/api/cases') {
            const cases = await Promise.all(manifest.cases.map(async c => {
              const availability = await Promise.all(Object.keys(predictionRuns).map(async kind => [
                kind, c.split === 'validation' && Boolean(await predictionFile(kind, c.id)),
              ]));
              return { id: c.id, modality: c.modality, split: c.split, ...Object.fromEntries(availability) };
            }));
            res.setHeader('Content-Type', 'application/json');
            res.setHeader('Cache-Control', 'no-store');
            return res.end(JSON.stringify(cases));
          }
          const match = url.pathname.match(/^\/api\/(image|reference|prediction|balanced|resenc)\/(topcow_(?:ct|mr)_\d+)\.nii\.gz$/);
          if (!match) { res.statusCode = 404; return res.end(); }
          const [, kind, id] = match;
          const entry = manifest.cases.find(c => c.id === id);
          const isPrediction = Object.hasOwn(predictionRuns, kind);
          if (!entry || (isPrediction && entry.split !== 'validation')) {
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
