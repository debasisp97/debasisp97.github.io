// Edit this file to change your name, links and work history everywhere on the site.
// Anything still holding a placeholder (example.com, yourprofile) is hidden on the site.
export const site = {
  name: 'Debasis Panda',
  initials: 'DP',
  role: 'Data Scientist · ML Engineer',
  pitch: 'Data scientist and ML engineer building LLM, RAG and GenAI systems on Databricks and Spark.',
  email: 'you@example.com', // TODO: your contact email
  links: {
    github: 'https://github.com/debasisp97',
    linkedin: 'https://www.linkedin.com/in/yourprofile', // TODO: your LinkedIn
  },
  resume: '/resume.pdf',
  resumeReady: false, // set to true once public/resume.pdf exists
  workReady: false, // set to true once the work entries below are real
};

export const githubUser = 'debasisp97';

// Short dated updates shown under "Latest" on the home page. Newest first.
export const updates = [
  { date: '2026-12', text: 'Rebuilt this site with Astro, with my ML and GenAI notes in one place.' },
  { date: '2026-07', text: 'Published an LLM learning roadmap, from foundations to agentic systems.' },
];

export const focus = [
  { title: 'LLMs and RAG', text: 'Retrieval, prompting, evaluation and agents.' },
  { title: 'ML on Databricks', text: 'Spark ML, MLflow, Hyperopt and model serving.' },
  { title: 'Applied ML', text: 'Regression, clustering and unsupervised methods.' },
];

// TODO: replace with your real roles, then set workReady to true.
export const work = [
  {
    role: 'Data Scientist',
    company: 'Company Name',
    period: 'Year – Present',
    location: '',
    points: ['Result you delivered, with a number.', 'Another result: what you built and what it changed.'],
    tech: ['Python', 'PySpark', 'Databricks'],
  },
];

export const skills = {
  'Machine learning': ['Spark ML', 'MLflow', 'Hyperopt', 'Feature Store'],
  'Generative AI': ['LLMs', 'RAG', 'Agents', 'Evaluation'],
  'Data and cloud': ['Python', 'PySpark', 'SQL', 'Databricks', 'Azure'],
};
