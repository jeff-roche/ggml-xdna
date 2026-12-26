// @ts-check
import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';

export default defineConfig({
  site: process.env.ASTRO_SITE || 'https://jeff-roche.github.io',
  base: process.env.ASTRO_BASE || '/ggml-xdna',
  integrations: [
    starlight({
      title: 'ggml-xdna',
      social: [{ icon: 'github', label: 'GitHub', href: 'https://github.com/jeff-roche/ggml-xdna' }],
      sidebar: [
        { label: 'Getting Started', items: ['getting-started/installation', 'getting-started/quickstart'] },
        { label: 'Guides', items: ['guides/benchmarking', 'guides/power-modes', 'guides/model-selection', 'guides/integrations'] },
        { label: 'Benchmarks', items: ['benchmarks/dense-matrix', 'benchmarks/moe-and-mxfp4'] },
        { label: 'Reference', items: ['reference/configuration', 'reference/troubleshooting'] },
      ],
    }),
  ],
});
