import { CheckCircle2, Eye, Lightbulb, Sparkles } from 'lucide-react';
import type { HintStep, SolutionStep } from '../types/study';
import { MathText } from './MathText';

interface ProgressiveHintsProps {
  hints: readonly HintStep[];
  revealedHints: number;
  onRevealHint: () => void;
  solutionSteps: readonly SolutionStep[];
  solutionRevealed: boolean;
  onRevealSolution: () => void;
  alternativePaths?: readonly { label: string; steps: string[] }[];
  verificationCheck?: string;
  keyTakeaway?: string;
  accent?: 'by-hand' | 'mental';
}

export function ProgressiveHints({
  hints,
  revealedHints,
  onRevealHint,
  solutionSteps,
  solutionRevealed,
  onRevealSolution,
  alternativePaths,
  verificationCheck,
  keyTakeaway,
  accent = 'by-hand',
}: ProgressiveHintsProps) {
  const hasMoreHints = revealedHints < hints.length;
  const accentBtn =
    accent === 'mental'
      ? 'border-mental/35 bg-mental-soft text-mental hover:bg-mental/15'
      : 'border-accent/35 bg-accent-soft text-accent hover:bg-accent/15';

  return (
    <div className="space-y-4">
      {/* Control bar */}
      <div className="flex flex-wrap items-center gap-2.5">
        {hasMoreHints && !solutionRevealed && (
          <button
            type="button"
            onClick={onRevealHint}
            className={`inline-flex items-center gap-2 rounded-lg border px-3.5 py-2 text-sm font-medium transition ${accentBtn}`}
          >
            <Lightbulb className="h-4 w-4" />
            <span>
              Reveal Hint {revealedHints + 1} of {hints.length}
            </span>
          </button>
        )}

        {!solutionRevealed && (
          <button
            type="button"
            onClick={onRevealSolution}
            className="inline-flex items-center gap-2 rounded-lg border border-border bg-surface px-3.5 py-2 text-sm font-medium text-ink-muted transition hover:border-ink/30 hover:text-ink"
          >
            <Eye className="h-4 w-4" />
            <span>Reveal Full Solution</span>
          </button>
        )}

        {revealedHints > 0 && !solutionRevealed && (
          <span className="text-xs text-ink-muted">
            {revealedHints} / {hints.length} hints revealed
          </span>
        )}
      </div>

      {/* Revealed hints ladder */}
      {revealedHints > 0 && (
        <div className="space-y-2.5">
          {hints.slice(0, revealedHints).map((hint, idx) => (
            <div
              key={`${idx}-${hint.title}`}
              className="rounded-xl border border-warn/30 bg-warn-soft/70 px-4 py-3"
            >
              <div className="mb-1 flex items-center gap-2 text-xs font-semibold uppercase tracking-wide text-warn">
                <Lightbulb className="h-3.5 w-3.5" />
                <span>
                  Hint {idx + 1}: {hint.title}
                </span>
              </div>
              <MathText text={hint.body} className="text-sm" />
            </div>
          ))}
        </div>
      )}

      {/* Full Worked Solution */}
      {solutionRevealed && (
        <div className="space-y-4 rounded-2xl border border-border bg-surface p-5 shadow-xs">
          <div className="flex items-center gap-2 border-b border-border pb-3">
            <CheckCircle2 className="h-4 w-4 text-success" />
            <h3 className="font-serif text-lg font-semibold text-ink">Worked Solution</h3>
          </div>

          <ol className="space-y-3">
            {solutionSteps.map((step, idx) => (
              <li key={idx} className="flex gap-3">
                <span className="mt-0.5 flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-surface-muted font-mono text-xs font-semibold text-ink-muted">
                  {idx + 1}
                </span>
                <div className="min-w-0 flex-1 space-y-1">
                  {step.label && (
                    <div className="text-xs font-semibold uppercase tracking-wide text-ink-muted">
                      {step.label}
                    </div>
                  )}
                  <MathText text={step.content} className="text-sm" />
                </div>
              </li>
            ))}
          </ol>

          {alternativePaths && alternativePaths.length > 0 && (
            <div className="rounded-xl border border-border bg-surface-muted/60 p-3.5">
              <div className="mb-2 flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide text-ink-muted">
                <Sparkles className="h-3.5 w-3.5 text-mental" />
                <span>Alternative Mental Path{alternativePaths.length > 1 ? 's' : ''}</span>
              </div>
              <div className="space-y-2.5">
                {alternativePaths.map((alt, idx) => (
                  <div key={idx} className="space-y-1">
                    <div className="text-xs font-semibold text-ink">{alt.label}</div>
                    {alt.steps.map((s, sIdx) => (
                      <MathText key={sIdx} text={s} className="text-sm text-ink-muted" />
                    ))}
                  </div>
                ))}
              </div>
            </div>
          )}

          {verificationCheck && (
            <div className="rounded-xl border border-success/25 bg-success-soft/70 px-4 py-3">
              <div className="mb-1 text-xs font-semibold uppercase tracking-wide text-success">
                Independent Verification Check
              </div>
              <MathText text={verificationCheck} className="text-sm" />
            </div>
          )}

          {keyTakeaway && (
            <div className="rounded-xl border border-accent/25 bg-accent-soft/60 px-4 py-3">
              <div className="mb-1 text-xs font-semibold uppercase tracking-wide text-accent">
                Key Takeaway
              </div>
              <MathText text={keyTakeaway} className="text-sm" />
            </div>
          )}
        </div>
      )}
    </div>
  );
}
