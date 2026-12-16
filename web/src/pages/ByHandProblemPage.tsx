import { useEffect, useMemo, useRef, useState } from 'react';
import { Link, useNavigate, useParams, useSearchParams } from 'react-router';
import { useLiveQuery } from 'dexie-react-hooks';
import {
  ArrowLeft,
  ArrowRight,
  Check,
  CheckCircle2,
  Clock,
  FileCode2,
  NotebookPen,
  RefreshCw,
  RotateCcw,
  Sparkles,
  X,
} from 'lucide-react';
import { db } from '../db/database';
import { recordCompletion, saveProblemScratchpad } from '../db/studyActions';
import {
  BY_HAND_PROBLEMS,
  getByHandProblem,
  getByHandTopic,
  getProblemsByTopic,
} from '../data/byHand';
import { checkAnswer, type CheckResult } from '../lib/mathEval';
import { createFreshRng } from '../lib/rng';
import type { ByHandProblem, ByHandTopic, SrsRating } from '../types/study';
import { MathText } from '../components/MathText';
import { ProgressiveHints } from '../components/ProgressiveHints';
import { SrsRatingBar } from '../components/SrsRatingBar';

export function ByHandProblemPage() {
  const { problemId } = useParams<{ problemId: string }>();
  const [searchParams] = useSearchParams();
  const isReviewMode = searchParams.get('mode') === 'review';

  const baseProblem = problemId ? getByHandProblem(problemId) : undefined;
  const topic = baseProblem ? getByHandTopic(baseProblem.topicId) : undefined;

  if (!baseProblem || !topic) {
    return (
      <div className="space-y-4 rounded-2xl border border-border bg-surface p-6">
        <h1 className="font-serif text-xl font-semibold">By-hand problem not found</h1>
        <Link to="/by-hand" className="text-sm font-medium text-accent hover:underline">
          ← Back to By-Hand Curriculum
        </Link>
      </div>
    );
  }

  return (
    <ByHandWorkspace
      key={baseProblem.id}
      baseProblem={baseProblem}
      topic={topic}
      isReviewMode={isReviewMode}
    />
  );
}

function ByHandWorkspace({
  baseProblem,
  topic,
  isReviewMode,
}: {
  baseProblem: ByHandProblem;
  topic: ByHandTopic;
  isReviewMode: boolean;
}) {
  const navigate = useNavigate();

  const [activeVariant, setActiveVariant] = useState<Omit<ByHandProblem, 'generateVariant'> | null>(
    null,
  );
  const problem = activeVariant ?? baseProblem;

  const [userInput, setUserInput] = useState('');
  const [checkResult, setCheckResult] = useState<CheckResult | null>(null);
  const [revealedHints, setRevealedHints] = useState(0);
  const [solutionRevealed, setSolutionRevealed] = useState(false);
  const [solved, setSolved] = useState(false);
  const [rubricChecks, setRubricChecks] = useState<boolean[]>(() =>
    baseProblem.answer.kind === 'self-grade' ? baseProblem.answer.rubric.map(() => false) : [],
  );
  const [scratchpadDraft, setScratchpadDraft] = useState<string | null>(null);
  const [scratchpadSavedAt, setScratchpadSavedAt] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [loggedBanner, setLoggedBanner] = useState<string | null>(null);

  const startTimeRef = useRef<number>(0);
  const saveTimeoutRef = useRef<number | null>(null);

  useEffect(() => {
    startTimeRef.current = Date.now();
    return () => {
      if (saveTimeoutRef.current) window.clearTimeout(saveTimeoutRef.current);
    };
  }, []);

  const problemState = useLiveQuery(() => db.problemStates.get(baseProblem.id), [baseProblem.id]);
  const scratchpad = scratchpadDraft ?? problemState?.scratchpad ?? '';

  const handleScratchpadChange = (val: string) => {
    setScratchpadDraft(val);
    if (saveTimeoutRef.current) window.clearTimeout(saveTimeoutRef.current);
    saveTimeoutRef.current = window.setTimeout(() => {
      void saveProblemScratchpad(baseProblem.id, baseProblem.topicId, val).then(() => {
        setScratchpadSavedAt('Saved locally');
      });
    }, 450);
  };

  const { prevProblem, nextProblem } = useMemo(() => {
    const topicProblems = getProblemsByTopic(baseProblem.topicId);
    const idxInTopic = topicProblems.findIndex((p) => p.id === baseProblem.id);
    if (idxInTopic >= 0 && topicProblems.length > 1) {
      return {
        prevProblem: topicProblems[idxInTopic - 1],
        nextProblem: topicProblems[idxInTopic + 1],
      };
    }
    const globalIdx = BY_HAND_PROBLEMS.findIndex((p) => p.id === baseProblem.id);
    return {
      prevProblem: BY_HAND_PROBLEMS[globalIdx - 1],
      nextProblem: BY_HAND_PROBLEMS[globalIdx + 1],
    };
  }, [baseProblem]);

  const handleGenerateVariant = () => {
    if (!baseProblem.generateVariant) return;
    const variant = baseProblem.generateVariant(createFreshRng());
    setActiveVariant(variant);
    setUserInput('');
    setCheckResult(null);
    setRevealedHints(0);
    setSolutionRevealed(false);
    setSolved(false);
    setLoggedBanner(null);
    startTimeRef.current = Date.now();
  };

  const handleRestoreBase = () => {
    setActiveVariant(null);
    setUserInput('');
    setCheckResult(null);
    setRevealedHints(0);
    setSolutionRevealed(false);
    setSolved(false);
    setLoggedBanner(null);
    startTimeRef.current = Date.now();
  };

  const handleCheck = (e: React.FormEvent) => {
    e.preventDefault();
    const res = checkAnswer(userInput, problem.answer);
    setCheckResult(res);
    if (res.correct) {
      setSolved(true);
      setSolutionRevealed(true);
    }
  };

  const handleRate = async (rating: SrsRating) => {
    if (saving) return;
    setSaving(true);
    try {
      const outcome =
        problem.answer.kind === 'self-grade'
          ? 'self-checked'
          : solved
            ? 'solved'
            : 'revealed';
      await recordCompletion({
        problemId: baseProblem.id,
        track: 'by-hand',
        nodeId: baseProblem.topicId,
        mode: isReviewMode ? 'review' : 'guided',
        outcome,
        hintsUsed: revealedHints,
        totalHints: problem.hints.length,
        elapsedMs: startTimeRef.current > 0 ? Date.now() - startTimeRef.current : 0,
        selfRating: rating,
        promptSnapshot: problem.title,
        userAnswer: userInput.trim() || undefined,
      });
      setLoggedBanner(
        rating === 1
          ? 'Logged for near-term revisit — keep the derivation fresh!'
          : 'Completion saved & next spaced review scheduled.',
      );
    } finally {
      setSaving(false);
    }
  };

  const isSelfGrade = problem.answer.kind === 'self-grade';

  return (
    <div className="space-y-6">
      {/* Breadcrumb bar */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2 text-sm text-ink-muted">
          <Link to="/by-hand" className="inline-flex items-center gap-1 hover:text-ink">
            <ArrowLeft className="h-4 w-4" />
            <span>By-Hand</span>
          </Link>
          <span>/</span>
          <span className="font-mono text-xs text-accent">Level {baseProblem.level}</span>
          <span>/</span>
          <span className="font-medium text-ink">{topic.title}</span>
        </div>

        <div className="flex items-center gap-2">
          {baseProblem.generateVariant && (
            <>
              <button
                type="button"
                onClick={handleGenerateVariant}
                className="inline-flex items-center gap-1.5 rounded-lg border border-accent/35 bg-accent-soft px-3 py-1.5 text-xs font-semibold text-accent transition hover:bg-accent/15"
              >
                <Sparkles className="h-3.5 w-3.5" />
                <span>Fresh Practice Variant</span>
              </button>
              {activeVariant && (
                <button
                  type="button"
                  onClick={handleRestoreBase}
                  className="inline-flex items-center gap-1 rounded-lg border border-border bg-surface px-2.5 py-1.5 text-xs text-ink-muted hover:text-ink"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                  <span>Original</span>
                </button>
              )}
            </>
          )}
        </div>
      </div>

      {/* Main 2-column study desk */}
      <div className="grid gap-6 lg:grid-cols-[1fr_320px]">
        {/* Left: Problem, Verification, Hints, Solution, SRS */}
        <div className="space-y-5">
          <section className="space-y-4 rounded-2xl border border-border bg-surface p-6 shadow-xs">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border pb-3">
              <div>
                <div className="flex flex-wrap items-center gap-2">
                  <span className="rounded-full bg-accent-soft px-2.5 py-0.5 text-xs font-semibold capitalize text-accent">
                    {problem.difficulty}
                  </span>
                  <span className="inline-flex items-center gap-1 font-mono text-xs text-ink-muted">
                    <Clock className="h-3.5 w-3.5" />~{problem.estimatedMinutes} min
                  </span>
                  <span className="text-xs text-ink-muted">
                    · {isSelfGrade ? 'Paper Proof / Self-Graded' : 'Hybrid Auto-Checked'}
                  </span>
                  {activeVariant && (
                    <span className="rounded-full bg-mental-soft px-2 py-0.5 text-xs font-medium text-mental">
                      Generated Variant
                    </span>
                  )}
                </div>
                <h1 className="mt-2 font-serif text-2xl font-semibold text-ink">
                  <MathText text={problem.title} />
                </h1>
              </div>

              {problemState?.status === 'completed' && (
                <span className="inline-flex items-center gap-1 rounded-full bg-success-soft px-3 py-1 text-xs font-semibold text-success">
                  <CheckCircle2 className="h-3.5 w-3.5" />
                  Completed
                </span>
              )}
            </div>

            <div className="rounded-xl bg-surface-muted/45 px-5 py-4">
              <MathText text={problem.statement} className="text-base" />
            </div>

            {/* Hybrid Verification Area */}
            {!isSelfGrade ? (
              <div className="space-y-3">
                <form onSubmit={handleCheck} className="flex flex-col gap-2.5 sm:flex-row">
                  <input
                    type="text"
                    value={userInput}
                    onChange={(e) => setUserInput(e.target.value)}
                    placeholder={
                      'placeholder' in problem.answer && problem.answer.placeholder
                        ? problem.answer.placeholder
                        : 'Enter your final result from paper (e.g. 3/4, (1, 2, 3), x^2 - 1)...'
                    }
                    className="flex-1 rounded-xl border border-border bg-paper px-4 py-2.5 font-mono text-sm text-ink placeholder:text-ink-muted/60 focus:border-accent focus:outline-none"
                  />
                  <button
                    type="submit"
                    className="inline-flex items-center justify-center gap-2 rounded-xl bg-accent px-5 py-2.5 text-sm font-semibold text-white transition hover:opacity-90"
                  >
                    <Check className="h-4 w-4" />
                    <span>Check Answer</span>
                  </button>
                </form>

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
                          Reference answer:{' '}
                          <span className="font-mono">{problem.answer.display}</span>
                        </p>
                      )}
                    </div>
                  </div>
                )}
              </div>
            ) : (
              <div className="rounded-xl border border-border bg-paper p-4">
                <div className="text-xs font-semibold uppercase tracking-wide text-accent">
                  Pen-and-Paper Proof / Derivation Flow
                </div>
                <p className="mt-1 text-sm text-ink-muted">
                  Write out your full derivation on paper (or sketch key steps in the scratchpad).
                  Use progressive hints if stuck, then reveal the worked solution and check off each
                  milestone below.
                </p>

                {solutionRevealed && problem.answer.kind === 'self-grade' && (
                  <div className="mt-3 space-y-2 border-t border-border pt-3">
                    <div className="text-xs font-semibold text-ink">Self-Check Rubric:</div>
                    {problem.answer.rubric.map((item, idx) => (
                      <label
                        key={idx}
                        className="flex cursor-pointer items-start gap-2.5 rounded-lg p-1.5 text-sm hover:bg-surface-muted/60"
                      >
                        <input
                          type="checkbox"
                          checked={rubricChecks[idx] ?? false}
                          onChange={() =>
                            setRubricChecks((prev) =>
                              prev.map((v, i) => (i === idx ? !v : v)),
                            )
                          }
                          className="mt-1 h-4 w-4 rounded border-border accent-accent"
                        />
                        <MathText text={item} className="text-sm" />
                      </label>
                    ))}
                  </div>
                )}
              </div>
            )}

            {/* Progressive Hints & Worked Solution */}
            <ProgressiveHints
              hints={problem.hints}
              revealedHints={revealedHints}
              onRevealHint={() => setRevealedHints((h) => Math.min(problem.hints.length, h + 1))}
              solutionSteps={problem.solutionSteps}
              solutionRevealed={solutionRevealed}
              onRevealSolution={() => setSolutionRevealed(true)}
              keyTakeaway={problem.keyTakeaway}
              accent="by-hand"
            />
          </section>

          {/* SRS Logging once checked or solution revealed */}
          {(solved || solutionRevealed) && (
            <div className="space-y-3">
              <SrsRatingBar
                currentSrs={
                  problemState
                    ? {
                        intervalDays: problemState.intervalDays,
                        easeFactor: problemState.easeFactor,
                        repetitions: problemState.repetitions,
                        nextReviewAt: problemState.nextReviewAt,
                        mastery: problemState.mastery,
                      }
                    : undefined
                }
                hintsUsed={revealedHints}
                totalHints={problem.hints.length}
                onRate={handleRate}
                disabled={saving}
                promptText="Record your mastery & schedule spaced review:"
              />

              {loggedBanner && (
                <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-success/35 bg-success-soft px-4 py-3 text-sm text-success">
                  <span className="font-medium">{loggedBanner}</span>
                  <div className="flex items-center gap-2">
                    {baseProblem.generateVariant && (
                      <button
                        type="button"
                        onClick={handleGenerateVariant}
                        className="inline-flex items-center gap-1 rounded-lg bg-surface px-3 py-1 text-xs font-semibold text-ink hover:opacity-90"
                      >
                        <RefreshCw className="h-3 w-3" />
                        <span>Drill Variant</span>
                      </button>
                    )}
                    {nextProblem && (
                      <button
                        type="button"
                        onClick={() => navigate(`/by-hand/problem/${nextProblem.id}`)}
                        className="inline-flex items-center gap-1 rounded-lg bg-success px-3 py-1 text-xs font-semibold text-white hover:opacity-90"
                      >
                        <span>Next Problem</span>
                        <ArrowRight className="h-3.5 w-3.5" />
                      </button>
                    )}
                  </div>
                </div>
              )}
            </div>
          )}

          {/* Prev / Next Navigation */}
          <div className="flex items-center justify-between gap-2 pt-2">
            {prevProblem ? (
              <Link
                to={`/by-hand/problem/${prevProblem.id}`}
                className="inline-flex items-center gap-1.5 rounded-xl border border-border bg-surface px-3.5 py-2 text-xs font-medium text-ink-muted transition hover:text-ink"
              >
                <ArrowLeft className="h-3.5 w-3.5" />
                <span className="max-w-[200px] truncate">{prevProblem.title}</span>
              </Link>
            ) : (
              <span />
            )}
            {nextProblem && (
              <Link
                to={`/by-hand/problem/${nextProblem.id}`}
                className="inline-flex items-center gap-1.5 rounded-xl border border-border bg-surface px-3.5 py-2 text-xs font-medium text-ink-muted transition hover:text-ink"
              >
                <span className="max-w-[200px] truncate">{nextProblem.title}</span>
                <ArrowRight className="h-3.5 w-3.5" />
              </Link>
            )}
          </div>
        </div>

        {/* Right: Persisted Paper Scratchpad & Metadata */}
        <aside className="space-y-4">
          <div className="rounded-2xl border border-border bg-surface p-4 shadow-xs">
            <div className="mb-2 flex items-center justify-between">
              <div className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide text-ink-muted">
                <NotebookPen className="h-3.5 w-3.5 text-accent" />
                <span>Scratchpad &amp; Paper Notes</span>
              </div>
              {scratchpadSavedAt && (
                <span className="text-[11px] text-success">{scratchpadSavedAt}</span>
              )}
            </div>
            <textarea
              value={scratchpad}
              onChange={(e) => handleScratchpadChange(e.target.value)}
              rows={9}
              placeholder="Jot intermediate steps, notebook page ref (e.g. Notebook p. 42), or mistakes to watch next time. Auto-saved in Dexie..."
              className="w-full resize-y rounded-xl border border-border bg-paper p-3 font-mono text-xs leading-relaxed text-ink placeholder:text-ink-muted/60 focus:border-accent focus:outline-none"
            />
          </div>

          <div className="space-y-2.5 rounded-2xl border border-border bg-surface p-4 text-xs">
            <div className="font-semibold uppercase tracking-wide text-ink-muted">
              Problem History
            </div>
            <div className="grid grid-cols-2 gap-2 font-mono">
              <div className="rounded-lg bg-surface-muted/70 p-2.5">
                <div className="text-[10px] text-ink-muted">Attempts</div>
                <div className="mt-0.5 text-sm font-semibold text-ink">
                  {problemState?.attempts ?? 0}
                </div>
              </div>
              <div className="rounded-lg bg-surface-muted/70 p-2.5">
                <div className="text-[10px] text-ink-muted">Best Hints</div>
                <div className="mt-0.5 text-sm font-semibold text-ink">
                  {problemState?.bestHintsUsed !== null && problemState?.bestHintsUsed !== undefined
                    ? problemState.bestHintsUsed
                    : '—'}
                </div>
              </div>
            </div>
            {baseProblem.courseworkRef && (
              <div className="border-t border-border pt-2.5">
                <div className="mb-1 flex items-center gap-1 text-[11px] font-medium text-ink-muted">
                  <FileCode2 className="h-3.5 w-3.5" />
                  <span>Paired Python Exercise</span>
                </div>
                <code className="block break-all rounded-lg bg-surface-muted px-2 py-1.5 font-mono text-[10px] text-ink">
                  {baseProblem.courseworkRef}
                </code>
              </div>
            )}
          </div>
        </aside>
      </div>
    </div>
  );
}
