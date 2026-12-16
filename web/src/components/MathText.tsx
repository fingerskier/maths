import { useMemo } from 'react';
import katex from 'katex';

interface Segment {
  kind: 'text' | 'inline-math' | 'block-math';
  value: string;
}

/**
 * Splits markdown-ish math prose containing $$...$$ (display) and $...$ (inline)
 * into renderable segments while leaving currency like "$50" safely as text.
 */
function parseMathSegments(input: string): Segment[] {
  const segments: Segment[] = [];
  const regex = /(\$\$[\s\S]+?\$\$|\$(?!\s)(?:\\.|[^$\\])+(?<!\s)\$)/g;
  let lastIndex = 0;

  for (const match of input.matchAll(regex)) {
    const idx = match.index ?? 0;
    if (idx > lastIndex) {
      segments.push({ kind: 'text', value: input.slice(lastIndex, idx) });
    }
    const raw = match[0];
    if (raw.startsWith('$$') && raw.endsWith('$$')) {
      segments.push({ kind: 'block-math', value: raw.slice(2, -2).trim() });
    } else {
      segments.push({ kind: 'inline-math', value: raw.slice(1, -1).trim() });
    }
    lastIndex = idx + raw.length;
  }

  if (lastIndex < input.length) {
    segments.push({ kind: 'text', value: input.slice(lastIndex) });
  }
  return segments;
}

function renderInlineFormatting(text: string): string {
  // Escape HTML first, then apply **bold** and `code`
  const escaped = text
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
  return escaped
    .replace(/\*\*(.+?)\*\*/g, '<strong class="font-semibold text-ink">$1</strong>')
    .replace(
      /`([^`]+)`/g,
      '<code class="rounded bg-surface-muted px-1 py-0.5 font-mono text-[0.9em]">$1</code>',
    );
}

interface MathTextProps {
  text: string;
  className?: string;
}

export function MathText({ text, className = '' }: MathTextProps) {
  const html = useMemo(() => {
    const paragraphs = text.split(/\n{2,}/);
    return paragraphs
      .map((para) => {
        const segments = parseMathSegments(para);
        const rendered = segments
          .map((seg) => {
            if (seg.kind === 'text') {
              return renderInlineFormatting(seg.value).replace(/\n/g, '<br />');
            }
            try {
              return katex.renderToString(seg.value, {
                displayMode: seg.kind === 'block-math',
                throwOnError: false,
                strict: false,
              });
            } catch {
              return `<code>${seg.value}</code>`;
            }
          })
          .join('');
        return `<p class="leading-relaxed">${rendered}</p>`;
      })
      .join('');
  }, [text]);

  return (
    <div
      className={`space-y-2.5 text-ink ${className}`}
      dangerouslySetInnerHTML={{ __html: html }}
    />
  );
}
