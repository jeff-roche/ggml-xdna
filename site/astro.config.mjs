// @ts-check
import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';

export default defineConfig({
  site: process.env.ASTRO_SITE || 'https://jeff-roche.github.io',
  base: process.env.ASTRO_BASE || '/ggml-xdna',
  integrations: [
    starlight({
      title: 'ggml-xdna',
      customCss: ['./src/styles/custom.css'],
      social: [{ icon: 'github', label: 'GitHub', href: 'https://github.com/jeff-roche/ggml-xdna' }],
      sidebar: [
        {
          label: 'Getting Started',
          items: [
            'getting-started/hardware-and-requirements',
            'getting-started/installation',
            'getting-started/quickstart',
          ],
        },
        { label: 'Guides', items: ['guides/benchmarking', 'guides/power-modes', 'guides/model-selection', 'guides/integrations'] },
        {
          label: 'Benchmarks',
          items: [
            'benchmarks/dense-matrix',
            'benchmarks/moe-and-mxfp4',
            {
              label: 'Model Reports',
              collapsed: true,
              items: [
                'benchmarks/models/deepseek-r1-distill-qwen-14b',
                'benchmarks/models/devstral-small-2-24b-instruct-2512',
                'benchmarks/models/gemma-4-12b-it',
                'benchmarks/models/gemma-4-31b-it',
                'benchmarks/models/gemma-4-e2b-it',
                'benchmarks/models/gemma-4-e4b-it',
                'benchmarks/models/inkling-2-mini',
                'benchmarks/models/llama-3.1-8b-instruct',
                'benchmarks/models/mimo-v2.6-distill-qwen-9b',
                'benchmarks/models/mistral-5-nano-95b-a7b',
                'benchmarks/models/mistral-small-3.2-24b-instruct-2506',
                'benchmarks/models/muse-glimmer-1.5-30b',
                'benchmarks/models/ornith-1.5-9b',
                'benchmarks/models/phi-4-14b',
                'benchmarks/models/qwen2.5-32b-instruct',
                'benchmarks/models/qwen3-14b',
                'benchmarks/models/qwen3.8-27b',
                'benchmarks/models/qwen3-8b',
                'benchmarks/models/qwen4-35b-a3b',
              ],
            },
          ],
        },
        { label: 'Reference', items: ['reference/configuration', 'reference/troubleshooting'] },
      ],
    }),
  ],
});
