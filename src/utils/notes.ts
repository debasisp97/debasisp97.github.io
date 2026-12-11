// Small helpers shared by pages.
export function readingTime(body: string | undefined): number {
  const text = (body ?? '').replace(/```[\s\S]*?```/g, ' ');
  const words = text.split(/\s+/).filter(Boolean).length;
  return Math.max(1, Math.round(words / 220));
}

export function topicSlug(topic: string): string {
  return topic.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');
}

// Order topics by focus rather than alphabetically. Unknown topics go last.
export const topicOrder = ['Generative AI', 'Databricks ML Associate', 'Machine Learning'];
export function sortTopics(topics: string[]): string[] {
  return [...topics].sort((a, b) => {
    const ia = topicOrder.indexOf(a), ib = topicOrder.indexOf(b);
    return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib) || a.localeCompare(b);
  });
}

export const topicColor: Record<string, string> = {
  'Generative AI': 'var(--t-genai)',
  'Databricks ML Associate': 'var(--t-dbx)',
  'Machine Learning': 'var(--accent)',
};

export const isPlaceholder = (v: string | undefined) =>
  !v || v.includes('example.com') || v.includes('yourprofile') || v.includes('TODO');
