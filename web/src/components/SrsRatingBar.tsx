import { computeNextSrs, formatInterval, type SrsState } from '../lib/srs';
import type { SrsRating } from '../types/study';

interface SrsRatingBarProps {
  currentSrs?: SrsState;
  hintsUsed: number;
  totalHints: number;
  onRate: (rating: SrsRating) => void;
  disabled?: boolean;
  promptText?: string;
}

const RATINGS: { rating: SrsRating; label: string; sub: string; cls: string }[] = [
  {
    rating: 1,
    label: 'Again',
    sub: 'Need another pass soon',
    cls: 'border-danger/35 bg-danger-soft text-danger hover:bg-danger/15',
  },
  {
    rating: 2,
    label: 'Hard',
    sub: 'Got there with effort',
    cls: 'border-warn/35 bg-warn-soft text-warn hover:bg-warn/15',
  },
  {
    rating: 3,
    label: 'Good',
    sub: 'Solid understanding',
    cls: 'border-accent/35 bg-accent-soft text-accent hover:bg-accent/15',
  },
  {
    rating: 4,
    label: 'Easy',
    sub: 'Effortless & fluent',
    cls: 'border-success/35 bg-success-soft text-success hover:bg-success/15',
  },
];

export function SrsRatingBar({
  currentSrs,
  hintsUsed,
  totalHints,
  onRate,
  disabled = false,
  promptText = 'Log completion & schedule next review:',
}: SrsRatingBarProps) {
  return (
    <div className="rounded-2xl border border-border bg-surface p-4 shadow-xs">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <p className="text-sm font-medium text-ink">{promptText}</p>
        <span className="text-xs text-ink-muted">
          {hintsUsed === 0
            ? 'Solved with 0 hints'
            : `Used ${hintsUsed} of ${totalHints} hint${totalHints === 1 ? '' : 's'}`}
        </span>
      </div>
      <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
        {RATINGS.map((item) => {
          const preview = computeNextSrs(currentSrs, item.rating, hintsUsed, totalHints);
          return (
            <button
              key={item.rating}
              type="button"
              disabled={disabled}
              onClick={() => onRate(item.rating)}
              className={`flex flex-col items-start rounded-xl border px-3.5 py-2.5 text-left transition disabled:opacity-50 ${item.cls}`}
            >
              <div className="flex w-full items-center justify-between gap-2">
                <span className="text-sm font-semibold">{item.label}</span>
                <span className="font-mono text-xs opacity-80">
                  {formatInterval(preview.intervalDays)}
                </span>
              </div>
              <span className="mt-0.5 text-[11px] opacity-80">{item.sub}</span>
            </button>
          );
        })}
      </div>
    </div>
  );
}
