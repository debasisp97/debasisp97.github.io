// Fetches public GitHub repos at build time. If GitHub is unreachable or
// rate-limited, it returns an empty list and the section hides itself.
export interface Repo { name: string; description: string | null; language: string | null; stars: number; url: string; updated: string }

export async function getRepos(user: string, limit = 6): Promise<Repo[]> {
  try {
    const res = await fetch(`https://api.github.com/users/${user}/repos?per_page=100&sort=updated`, {
      headers: { Accept: 'application/vnd.github+json', 'User-Agent': 'personal-site-build' },
    });
    if (!res.ok) return [];
    const data: any[] = await res.json();
    return data
      .filter((r) => !r.fork && !r.archived && r.name.toLowerCase() !== `${user.toLowerCase()}.github.io`)
      .sort((a, b) => b.stargazers_count - a.stargazers_count || b.pushed_at.localeCompare(a.pushed_at))
      .slice(0, limit)
      .map((r) => ({ name: r.name, description: r.description, language: r.language, stars: r.stargazers_count, url: r.html_url, updated: r.pushed_at }));
  } catch {
    return [];
  }
}
