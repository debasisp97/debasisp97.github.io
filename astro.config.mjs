import { defineConfig } from 'astro/config';
import mdx from '@astrojs/mdx';
import sitemap from '@astrojs/sitemap';

// Each host sets SITE_URL to its own address (see README). GitHub Pages is the fallback.
export default defineConfig({
  site: process.env.SITE_URL || 'https://debasisp97.github.io',
  integrations: [mdx(), sitemap()],
  markdown: {
    shikiConfig: {
      themes: { light: 'github-light', dark: 'github-dark-dimmed' },
      defaultColor: false,
    },
  },
});
