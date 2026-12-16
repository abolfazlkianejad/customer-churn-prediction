import fs from 'node:fs';
import path from 'node:path';
import express from 'express';
import { createApp } from './src/server/app.js';
import { loadArtifacts } from './src/server/artifacts.js';
import { getSettings } from './src/server/config.js';

export function attachProductionStatic(
  app: express.Express,
  distDir: string,
  apiPrefix = '/api/v1',
): void {
  const indexHtml = path.join(distDir, 'index.html');
  if (!fs.existsSync(indexHtml)) {
    throw new Error(
      `Production build not found at ${indexHtml}. Run "npm run build" before starting in production.`,
    );
  }

  app.use(express.static(distDir));

  app.use((req, res, next) => {
    if (req.path.startsWith('/dashboard-api') || (apiPrefix && req.path.startsWith(apiPrefix))) {
      res.status(404).json({
        detail: {
          code: 'not_found',
          message: 'API endpoint not found.',
        },
      });
      return;
    }
    if (req.method !== 'GET' && req.method !== 'HEAD') {
      next();
      return;
    }
    res.sendFile(indexHtml);
  });
}

async function startServer(): Promise<void> {
  const settings = getSettings();
  const artifacts = loadArtifacts(settings);
  const app = createApp({ settings, artifacts });

  const isProd = process.env.NODE_ENV === 'production';
  if (!isProd) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true, host: '0.0.0.0', port: settings.apiPort },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    attachProductionStatic(app, path.resolve('dist'), settings.apiPrefix);
  }

  app.listen(settings.apiPort, '0.0.0.0', () => {
    console.log(
      JSON.stringify({
        event: 'smartpredict_server_started',
        host: '0.0.0.0',
        port: settings.apiPort,
        environment: settings.environment,
        api_prefix: settings.apiPrefix,
        upstream_base_url: settings.upstreamBaseUrl,
        auth_configured: Boolean(settings.apiKey),
        model: artifacts.selectedModel,
        features: artifacts.featureNames.length,
        threshold: artifacts.threshold,
      }),
    );
  });
}

if (process.argv[1] && import.meta.url.endsWith(path.basename(process.argv[1]))) {
  startServer().catch((err) => {
    console.error('Failed to start SmartPredict server:', err);
    process.exit(1);
  });
}
