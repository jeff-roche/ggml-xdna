import { defineCollection } from 'astro:content';
import { glob } from 'astro/loaders';
import { docsSchema } from '@astrojs/starlight/schema';

export const collections = {
	docs: defineCollection({
		loader: glob({
			base: '../',
			pattern: [
				'site/src/content/docs/**/[^_]*.{md,mdx}',
				'docs/benchmarks/[^_]*.md',
				'!docs/benchmarks/README.md',
			],
			generateId: ({ entry, data }) => {
				if (typeof data.slug === 'string') return data.slug;
				if (entry.startsWith('docs/benchmarks/')) {
					return entry.replace(/^docs\/benchmarks\//, 'benchmarks/models/').replace(/\.md$/, '');
				}
				return entry.replace(/^site\/src\/content\/docs\//, '').replace(/\.mdx?$/, '');
			},
		}),
		schema: docsSchema(),
	}),
};
