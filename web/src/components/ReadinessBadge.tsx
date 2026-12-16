import type { NodeReadiness } from '../lib/srs';

const STYLES: Record<NodeReadiness, { label: string; cls: string }> = {
  mastered: {
    label: 'Mastered',
    cls: 'bg-success-soft text-success border-success/25',
  },
  'in-progress': {
    label: 'In Progress',
    cls: 'bg-accent-soft text-accent border-accent/25',
  },
  recommended: {
    label: 'Recommended',
    cls: 'bg-mental-soft text-mental border-mental/25',
  },
  ready: {
    label: 'Ready',
    cls: 'bg-surface-muted text-ink border-border',
  },
  ahead: {
    label: 'Ahead of prereqs',
    cls: 'bg-surface-muted text-ink-muted border-border',
  },
};

export function ReadinessBadge({ readiness }: { readiness: NodeReadiness }) {
  const { label, cls } = STYLES[readiness];
  return (
    <span className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-medium ${cls}`}>
      {label}
    </span>
  );
}
