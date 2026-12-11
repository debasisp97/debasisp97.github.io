# debasisp97.github.io

My personal site and notes, built with [Astro](https://astro.build) and hosted free on GitHub Pages at https://debasisp97.github.io.

## Run it on your computer

You need Node.js 22.23 or newer.

```bash
npm install
npm run dev
```

Then open http://localhost:4321. Changes show up as you save.

## Change your details

Edit `src/data/site.ts`: name, role, pitch, email, links, work history, skills and the "Latest" list.
Placeholder links (example.com, `yourprofile`) stay hidden on the site until you replace them.
- Resume: put it at `public/resume.pdf` and set `resumeReady: true`.
- Work page: fill in `work` and set `workReady: true` to show it in the menu.
- Featured notes: add `featured: true` to a note's front matter.
- Link-preview image: `public/og.png` (1200 × 630).

Write your About page in `src/pages/about.astro`. The "On GitHub" section on the home page lists your public repos at build time and hides itself if GitHub can't be reached.

## Add, edit or remove a note

Notes live in `src/content/notes/<topic>/`. Each file starts with:

```
---
title: "Your note title"
topic: Machine Learning
order: 5
---
```

Notes with the same `topic` are grouped together on the Notes page. A new topic name makes a new group. Set `draft: true` to hide a note.

## Add, edit or remove a blog post

- **Add:** create a file in `src/content/posts/`, like `my-new-post.md`. Copy the top section from `agents-in-practice.mdx` and remove `draft: true`.
- **Edit:** change the file.
- **Hide:** set `draft: true` at the top.
- **Remove:** delete the file.

Tags at the top (`tags: [ai-agents]`) group posts into topic pages automatically.

## Add a project or demo

Create a file in `src/content/projects/`. Copy `support-agent.mdx` as a starting point.

- **Video:** upload to YouTube (unlisted is fine) and set `video: VIDEO_ID` at the top, or in an `.mdx` file write `<YouTube id="VIDEO_ID" />`.
- **Live demo:** host it free on Hugging Face Spaces or Streamlit Community Cloud, then write `<Embed src="https://your-demo-url" />` in an `.mdx` file.
- **GIF or screenshot:** put it in `public/images/` and write `![Demo](/images/demo.gif)`.
- **Show on the home page:** set `featured: true`. Use `order:` to sort.

## Publish changes

```bash
git add .
git commit -m "New post"
git push
```

GitHub Actions rebuilds and publishes the site by itself within a couple of minutes.

## Hosting

Every push to `main` publishes the site in two places:

- **Cloudflare Workers** (main site): Workers Builds rebuilds on each push. In the Worker's **Settings > Build > Variables**, set `SITE_URL` to the Cloudflare address so links and previews use it.
- **GitHub Pages** (backup): `.github/workflows/pages.yml`. In the repo's **Settings > Pages**, **Source** should be **GitHub Actions**.

A push to any other branch gets a Cloudflare preview address, so you can check changes before merging.

## Turn on analytics (free)

Cloudflare Web Analytics shows page views, visitors, top pages, countries, where visitors came from and their devices. It doesn't use cookies and doesn't show who a visitor is.

1. Sign up free at https://dash.cloudflare.com and open **Web Analytics**.
2. Add a site, enter `debasisp97.github.io`, and copy the token from the script it shows (the value after `"token":`).
3. In this repo on GitHub, open **Settings > Secrets and variables > Actions > Variables** and add a variable named `CF_ANALYTICS_TOKEN` with that token.
4. For the Cloudflare site, add the same token as `PUBLIC_CF_ANALYTICS_TOKEN` in the Worker's **Settings > Build > Variables**.
5. Push any change, or run the workflow from the **Actions** tab. Views start showing in Cloudflare within a few minutes.
