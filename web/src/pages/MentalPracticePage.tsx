import { useEffect, useMemo, useRef, useState } from 'react';
import { Link, useParams, useSearchParams } from 'react-router';
import { useLiveQuery } from 'dexie-react-hooks';
import {
  ArrowLeft,
  BookOpen,
  Check,
  Clock,
  RefreshCw,
  Shuffle,
  Sparkles,
  X,
} from 'lucide-react';
import { db } from '../db/database';
import { getPreferences, recordCompletion } from '../db/studyActions';
import {
  generateStrategyMixProblem,
  getMentalNode,
  MENTAL_LAYERS,
} from '../data/mental';
import { checkAnswer, type CheckResult } from '../lib/mathEval';
import { createFreshRng } from '../lib/rng';
import type {
  Difficulty,
  GeneratedMentalProblem,
  MentalLayerId,
  MentalNode,
  SrsRating,
} from '../types/study';
import { MathText } from '../components/MathText';
import { ProgressiveHints } from '../components/ProgressiveHints';
import { SrsRatingBar } from '../components/SrsRatingBar';

const DIFFICULTIES: { id: Difficulty; label: string }[] = [
  { id: 'warmup', label: 'Warmup' },
  { id: 'standard', label: 'Standard' },
  { id: 'stretch', label: 'Stretch' },
];

const ALL_LAYERS: MentalLayerId[] = [1, 2, 3, 4, 5, 6];

function buildMentalProblem(
  strategyMode: boolean,
  focusedNode: MentalNode | undefined,
  difficulty: Difficulty,
  allowedLayers: MentalLayerId[],
  prevNodeId?: string,
): GeneratedMentalProblem | null {
  const rng = createFreshRng();
  if (strategyMode) {
    return generateStrategyMixProblem(difficulty, rng, allowedLayers, prevNodeId);
  }
  return focusedNode ? focusedNode.generate(difficulty, rng) : null;
}

export function MentalPracticePage({ strategyMode = false }: { strategyMode?: boolean }) {
  const { nodeId } = useParams<{ nodeId: string }>();
  const [searchParams, setSearchParams] = useSearchParams();
  const isReviewMode = searchParams.get('mode') === 'review';
  const showGuideInitially = !strategyMode && searchParams.get('tab') === 'guide';

  const focusedNode = !strategyMode && nodeId ? getMentalNode(nodeId) : undefined;

  if (!strategyMode && !focusedNode) {
    return (
      <div className="space-y-4 rounded-2xl border border-border bg-surface p-6">
        <h1 className="font-serif text-xl font-semibold">Mental math node not found</h1>
        <Link to="/mental" className="text-sm font-medium text-mental hover:underline">
          ← Back to Mental Maths Map
        </Link>
      </div>
    );
  }

  return (
    <MentalPracticeWorkspace
      key={strategyMode ? 'strategy' : (focusedNode?.id ?? 'unknown')}
      strategyMode={strategyMode}
      focusedNode={focusedNode}
      isReviewMode={isReviewMode}
      initialShowGuide={showGuideInitially}
      onGuideParamChange={(open) => setSearchParams(open ? { tab: 'guide' } : {})}
    />
  );
}

function MentalPracticeWorkspace({
  strategyMode,
  focusedNode,
  isReviewMode,
  initialShowGuide,
  onGuideParamChange,
}: {
  strategyMode: boolean;
  focusedNode: MentalNode | undefined;
  isReviewMode: boolean;
  initialShowGuide: boolean;
  onGuideParamChange: (open: boolean) => void;
}) {
  const [difficulty, setDifficulty] = useState<Difficulty>('standard');
  const [allowedLayers, setAllowedLayers] = useState<MentalLayerId[]>(ALL_LAYERS);
  const [showGuide, setShowGuide] = useState<boolean>(initialShowGuide);

  const [problem, setProblem] = useState<GeneratedMentalProblem | null>(() =>
    buildMentalProblem(strategyMode, focusedNode, 'standard', ALL_LAYERS),
  );
  const [userInput, setUserInput] = useState('');
  const [checkResult, setCheckResult] = useState<CheckResult | null>(null);
  const [revealedHints, setRevealedHints] = useState(0);
  const [solutionRevealed, setSolutionRevealed] = useState(false);
  const [solved, setSolved] = useState(false);
  const [sessionCount, setSessionCount] = useState(0);
  const [saving, setSaving] = useState(false);

  const [showTimer, setShowTimer] = useState(false);
  const [elapsedMs, setElapsedMs] = useState(0);
  const startTimeRef = useRef<number>(0);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    void getPreferences().then((p) => {
      setShowTimer(p.showTimerWhileSolving);
    });
  }, []);

  useEffect(() => {
    startTimeRef.current = Date.now();
  }, [problem?.instanceId]);

  useEffect(() => {
    if (solved || solutionRevealed) return;
    const id = window.setInterval(() => {
      if (startTimeRef.current > 0) {
        setElapsedMs(Date.now() - startTimeRef.current);
      }
    }, 250);
    return () => window.clearInterval(id);
  }, [solved, solutionRevealed, problem?.instanceId]);

  const loadProblem = (
    nextDiff: Difficulty,
    nextLayers: MentalLayerId[],
    prevNodeId?: string,
  ) => {
    setProblem(buildMentalProblem(strategyMode, focusedNode, nextDiff, nextLayers, prevNodeId));
    setUserInput('');
    setCheckResult(null);
    setRevealedHints(0);
    setSolutionRevealed(false);
    setSolved(false);
    setElapsedMs(0);
    setTimeout(() => inputRef.current?.focus(), 20);
  };

  const activeNodeId = problem?.nodeId ?? focusedNode?.id ?? '';
  const activeNode = useMemo(
    () => (activeNodeId ? getMentalNode(activeNodeId) : undefined),
    [activeNodeId],
  );

  const nodeProgress = useLiveQuery(
    () => (activeNodeId ? db.nodeProgress.get(activeNodeId) : undefined),
    [activeNodeId],
  );

  const handleDifficultyChange = (nextDiff: Difficulty) => {
    setDifficulty(nextDiff);
    loadProblem(nextDiff, allowedLayers, problem?.nodeId);
  };

  const toggleLayer = (layerId: MentalLayerId) => {
    const nextLayers = allowedLayers.includes(layerId)
      ? allowedLayers.length > 1
        ? allowedLayers.filter((l) => l !== layerId)
        : allowedLayers
      : [...allowedLayers, layerId].sort((a, b) => a - b);
    setAllowedLayers(nextLayers);
    loadProblem(difficulty, nextLayers, problem?.nodeId);
  };

  const handleCheck = (e: React.FormEvent) => {
    e.preventDefault();
    if (!problem) return;
    const res = checkAnswer(userInput, problem.answer);
    setCheckResult(res);
    if (res.correct) {
      if (startTimeRef.current > 0) setElapsedMs(Date.now() - startTimeRef.current);
      setSolved(true);
      setSolutionRevealed(true);
    }
  };

  const handleRate = async (rating: SrsRating) => {
    if (!problem || saving) return;
    setSaving(true);
    try {
      await recordCompletion({
        problemId: problem.instanceId,
        track: 'mental',
        nodeId: problem.nodeId,
        mode: isReviewMode ? 'review' : strategyMode ? 'strategy' : 'guided',
        outcome: solved ? 'solved' : 'revealed',
        hintsUsed: revealedHints,
        totalHints: problem.hints.length,
        elapsedMs: elapsedMs || (startTimeRef.current > 0 ? Date.now() - startTimeRef.current : 0),
        selfRating: rating,
        promptSnapshot: problem.prompt,
        userAnswer: userInput.trim() || undefined,
      });
      setSessionCount((c) => c + 1);
      loadProblem(difficulty, allowedLayers, problem.nodeId);
    } finally {
      setSaving(false);
    }
  };

  const formatClock = (ms: number) => {
    const secs = Math.floor(ms / 1000);
    const m = Math.floor(secs / 60);
    const s = secs % 60;
    return `${m}:${String(s).padStart(2, '0')}`;
  };

  const revealIdentity = !strategyMode || solved || solutionRevealed;

  return (
    <div className="mx-auto max-w-3xl space-y-6">
      {/* Top breadcrumb & controls */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <Link
          to="/mental"
          className="inline-flex items-center gap-1.5 text-sm font-medium text-ink-muted transition hover:text-ink"
        >
          <ArrowLeft className="h-4 w-4" />
          <span>Mental Map</span>
        </Link>

        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex rounded-lg border border-border bg-surface p-0.5">
            {DIFFICULTIES.map((d) => (
              <button
                key={d.id}
                type="button"
                onClick={() => handleDifficultyChange(d.id)}
                className={`rounded-md px-2.5 py-1 text-xs font-medium transition ${
                  difficulty === d.id
                    ? 'bg-mental text-white'
                    : 'text-ink-muted hover:text-ink'
                }`}
              >
                {d.label}
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={() => setShowTimer((t) => !t)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-border bg-surface px-2.5 py-1.5 font-mono text-xs text-ink-muted transition hover:text-ink"
            title="Toggle visible stopwatch"
          >
            <Clock className="h-3.5 w-3.5" />
            <span>{showTimer || solved || solutionRevealed ? formatClock(elapsedMs) : 'Timer'}</span>
          </button>

          {!strategyMode && focusedNode && (
            <button
              type="button"
              onClick={() => {
                const next = !showGuide;
                setShowGuide(next);
                onGuideParamChange(next);
              }}
              className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-semibold transition ${
                showGuide
                  ? 'border-mental bg-mental-soft text-mental'
                  : 'border-border bg-surface text-ink-muted hover:text-ink'
              }`}
            >
              <BookOpen className="h-3.5 w-3.5" />
              <span>{showGuide ? 'Hide Guide' : 'Technique Guide'}</span>
            </button>
          )}
        </div>
      </div>

      {/* Header card */}
      <div className="space-y-2">
        {strategyMode ? (
          <>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-mental">
                <Shuffle className="h-3.5 w-3.5" />
                <span>Unlabeled Strategy Selection</span>
              </div>
              {sessionCount > 0 && (
                <span className="font-mono text-xs text-ink-muted">
                  {sessionCount} completed this session
                </span>
              )}
            </div>
            <h1 className="font-serif text-2xl font-semibold text-ink">
              Spot the cleanest mental transformation on your own
            </h1>
            <div className="flex flex-wrap items-center gap-1.5 pt-1">
              <span className="mr-1 text-xs text-ink-muted">Include layers:</span>
              {MENTAL_LAYERS.filter((l) => l.id <= 6).map((layer) => {
                const active = allowedLayers.includes(layer.id);
                return (
                  <button
                    key={layer.id}
                    type="button"
                    onClick={() => toggleLayer(layer.id)}
                    className={`rounded-full border px-2.5 py-0.5 text-xs font-medium transition ${
                      active
                        ? 'border-mental/50 bg-mental-soft text-mental'
                        : 'border-border bg-surface text-ink-muted opacity-65 hover:opacity-100'
                    }`}
                  >
                    L{layer.id}: {layer.title.split(' ')[0]}
                  </button>
                );
              })}
            </div>
          </>
        ) : (
          focusedNode && (
            <>
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-mono text-xs font-semibold uppercase tracking-wider text-mental">
                  Layer {focusedNode.layer} · {focusedNode.category}
                </span>
                <span className="font-mono text-xs text-ink-muted">
                  Mastery {nodeProgress?.mastery ?? 0}% · {sessionCount} this session
                </span>
              </div>
              <h1 className="font-serif text-2xl font-semibold text-ink sm:text-3xl">
                {focusedNode.title}
              </h1>
              <p className="text-sm text-ink-muted">{focusedNode.shortDescription}</p>
            </>
          )
        )}
      </div>

      {/* Collapsible System-Agnostic Technique Guide (Focused mode only) */}
      {showGuide && focusedNode && (
        <section className="space-y-4 rounded-2xl border border-mental/30 bg-surface p-5 shadow-xs">
          <div className="border-b border-border pb-3">
            <h2 className="font-serif text-lg font-semibold text-ink">
              Structural Transformation Guide
            </h2>
          </div>

          <div className="grid gap-4 sm:grid-cols-2">
            <div className="space-y-1">
              <div className="text-xs font-semibold uppercase tracking-wide text-mental">
                When to Spot It
              </div>
              <MathText text={focusedNode.guide.pattern} className="text-sm" />
            </div>
            <div className="space-y-1">
              <div className="text-xs font-semibold uppercase tracking-wide text-mental">
                Core Transformation
              </div>
              <MathText text={focusedNode.guide.transformation} className="text-sm" />
            </div>
          </div>

          <div className="space-y-1">
            <div className="text-xs font-semibold uppercase tracking-wide text-ink-muted">
              Why It Works
            </div>
            <MathText text={focusedNode.guide.whyItWorks} className="text-sm text-ink-muted" />
          </div>

          <div className="grid gap-4 sm:grid-cols-2">
            <div className="space-y-1.5">
              <div className="text-xs font-semibold uppercase tracking-wide text-ink-muted">
                Mental Procedure
              </div>
              <ol className="list-decimal space-y-1 pl-4 text-sm text-ink">
                {focusedNode.guide.mentalFlow.map((step, i) => (
                  <li key={i}>
                    <MathText text={step} className="inline text-sm" />
                  </li>
                ))}
              </ol>
            </div>
            <div className="space-y-3">
              <div className="space-y-1">
                <div className="text-xs font-semibold uppercase tracking-wide text-ink-muted">
                  Working-Memory Strategy
                </div>
                <MathText text={focusedNode.guide.workingMemory} className="text-sm" />
              </div>
              <div className="space-y-1">
                <div className="text-xs font-semibold uppercase tracking-wide text-ink-muted">
                  Quick Verification
                </div>
                <MathText text={focusedNode.guide.verification} className="text-sm" />
              </div>
            </div>
          </div>

          <div className="rounded-xl border border-border bg-surface-muted/60 p-3.5">
            <div className="mb-2 text-xs font-semibold uppercase tracking-wide text-ink-muted">
              Worked Examples
            </div>
            <div className="grid gap-3 sm:grid-cols-2">
              {focusedNode.guide.workedExamples.map((ex, idx) => (
                <div key={idx} className="rounded-lg border border-border bg-surface p-3 text-sm">
                  <div className="font-semibold text-ink">
                    <MathText text={ex.problem} />
                  </div>
                  <ul className="mt-1.5 space-y-1 text-xs text-ink-muted">
                    {ex.steps.map((s, si) => (
                      <li key={si}>
                        <MathText text={`• ${s}`} className="text-xs" />
                      </li>
                    ))}
                  </ul>
                  <div className="mt-2 text-xs font-semibold text-success">
                    <MathText text={`Result: ${ex.answer}`} className="text-xs" />
                  </div>
                </div>
              ))}
            </div>
          </div>

          {focusedNode.guide.pitfalls.length > 0 && (
            <div className="space-y-1">
              <div className="text-xs font-semibold uppercase tracking-wide text-warn">
                Common Failure Modes
              </div>
              <ul className="space-y-1 text-xs text-ink-muted">
                {focusedNode.guide.pitfalls.map((p, idx) => (
                  <li key={idx}>
                    <MathText text={`• ${p}`} className="text-xs" />
                  </li>
                ))}
              </ul>
            </div>
          )}
        </section>
      )}

      {/* Problem Workspace Card */}
      {problem && (
        <section className="space-y-5 rounded-2xl border border-border bg-surface p-6 shadow-xs">
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs font-medium text-ink-muted">
              {problem.contextNote ?? 'Work it out mentally before typing'}
            </span>
            <button
              type="button"
              onClick={() => loadProblem(difficulty, allowedLayers, problem.nodeId)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-border px-2.5 py-1 text-xs font-medium text-ink-muted transition hover:border-ink/30 hover:text-ink"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              <span>Fresh Problem</span>
            </button>
          </div>

          <div className="rounded-xl bg-surface-muted/50 px-5 py-6 text-center">
            <MathText text={problem.prompt} className="text-lg font-medium sm:text-xl" />
          </div>

          {/* Answer Input Form */}
          <form onSubmit={handleCheck} className="flex flex-col gap-2.5 sm:flex-row">
            <input
              ref={inputRef}
              type="text"
              value={userInput}
              onChange={(e) => setUserInput(e.target.value)}
              disabled={solved}
              placeholder={
                problem.answer.kind === 'number' && problem.answer.placeholder
                  ? problem.answer.placeholder
                  : 'Type your mental answer (e.g. 700, 3/4, 4.2e6)...'
              }
              className="flex-1 rounded-xl border border-border bg-paper px-4 py-2.5 font-mono text-base text-ink placeholder:text-ink-muted/60 focus:border-mental focus:outline-none disabled:opacity-70"
            />
            <button
              type="submit"
              disabled={solved}
              className="inline-flex items-center justify-center gap-2 rounded-xl bg-mental px-5 py-2.5 text-sm font-semibold text-white transition hover:opacity-90 disabled:opacity-50"
            >
              <Check className="h-4 w-4" />
              <span>Check</span>
            </button>
          </form>

          {/* Instant Check Feedback */}
          {checkResult && (
            <div
              className={`flex items-start gap-2.5 rounded-xl border px-4 py-3 text-sm ${
                checkResult.correct
                  ? 'border-success/35 bg-success-soft text-success'
                  : 'border-danger/35 bg-danger-soft text-danger'
              }`}
            >
              {checkResult.correct ? (
                <Check className="mt-0.5 h-4 w-4 shrink-0" />
              ) : (
                <X className="mt-0.5 h-4 w-4 shrink-0" />
              )}
              <div>
                <p className="font-medium">{checkResult.feedback}</p>
                {checkResult.correct && (
                  <p className="mt-0.5 text-xs opacity-85">
                    Reference: <span className="font-mono">{problem.answer.display}</span> · Time:{' '}
                    <span className="font-mono">{formatClock(elapsedMs)}</span>
                  </p>
                )}
              </div>
            </div>
          )}

          {/* Strategy Mode Pattern Reveal after solving or revealing */}
          {strategyMode && revealIdentity && activeNode && (
            <div className="rounded-xl border border-mental/30 bg-mental-soft/60 px-4 py-3.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide text-mental">
                  <Sparkles className="h-3.5 w-3.5" />
                  <span>
                    Structure Revealed: {activeNode.title} (Layer {activeNode.layer})
                  </span>
                </div>
                <Link
                  to={`/mental/node/${activeNode.id}?tab=guide`}
                  className="text-xs font-semibold text-mental hover:underline"
                >
                  Open full guide →
                </Link>
              </div>
              <MathText text={problem.patternReveal} className="mt-1.5 text-sm" />
            </div>
          )}

          {/* Progressive Hints & Full Solution */}
          <ProgressiveHints
            hints={problem.hints}
            revealedHints={revealedHints}
            onRevealHint={() => setRevealedHints((h) => Math.min(problem.hints.length, h + 1))}
            solutionSteps={problem.solutionSteps}
            solutionRevealed={solutionRevealed}
            onRevealSolution={() => {
              if (startTimeRef.current > 0) setElapsedMs(Date.now() - startTimeRef.current);
              setSolutionRevealed(true);
            }}
            alternativePaths={problem.alternativePaths}
            verificationCheck={problem.verificationCheck}
            accent="mental"
          />
        </section>
      )}

      {/* SRS Logging Bar once solved or revealed */}
      {problem && (solved || solutionRevealed) && (
        <SrsRatingBar
          currentSrs={
            nodeProgress
              ? {
                  intervalDays: nodeProgress.intervalDays,
                  easeFactor: nodeProgress.easeFactor,
                  repetitions: nodeProgress.repetitions,
                  nextReviewAt: nodeProgress.nextReviewAt,
                  mastery: nodeProgress.mastery,
                }
              : undefined
          }
          hintsUsed={revealedHints}
          totalHints={problem.hints.length}
          onRate={handleRate}
          disabled={saving}
          promptText="How fluent did this feel? Rate to log completion & load the next problem:"
        />
      )}
    </div>
  );
}
