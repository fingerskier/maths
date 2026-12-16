import { describe, expect, it } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';
import { App } from './App';

describe('App end-to-end flows', () => {
  it('renders the Study Hub with both By-Hand and Mental Maths tracks', async () => {
    window.location.hash = '#/';
    render(<App />);
    expect(
      await screen.findByText(/Build mathematical fluency by hand and in your head/i),
    ).toBeInTheDocument();
    expect(screen.getByText(/Pen-and-Paper Curriculum \(Levels 0–8\)/i)).toBeInTheDocument();
    expect(screen.getByText(/Structural Transformations & Strategy/i)).toBeInTheDocument();
  });

  it('supports progressive hints and symbolic answer verification on a By-Hand problem', async () => {
    window.location.hash = '#/by-hand/problem/bh-0-alg-poly-div';
    render(<App />);

    expect(await screen.findByText(/Polynomial Long Division & Factoring/i)).toBeInTheDocument();

    // Progressive hint reveal
    const hintBtn = screen.getByRole('button', { name: /Reveal Hint 1 of 3/i });
    fireEvent.click(hintBtn);
    expect(await screen.findByText(/Hint 1: First term of the quotient/i)).toBeInTheDocument();

    // Submit algebraically equivalent factored form "(x - 3)(x + 2)"
    const input = screen.getByPlaceholderText(/x\^2 - x - 6/i);
    fireEvent.change(input, { target: { value: '(x - 3)(x + 2)' } });
    fireEvent.click(screen.getByRole('button', { name: /Check Answer/i }));

    expect(await screen.findByText(/Algebraically equivalent/i)).toBeInTheDocument();
    expect(await screen.findByText(/Record your mastery/i)).toBeInTheDocument();
  });

  it('loads Mental Maths unlabeled Strategy Selection without revealing technique title before solve', async () => {
    window.location.hash = '#/mental/strategy';
    render(<App />);

    expect(await screen.findByText(/Unlabeled Strategy Selection/i)).toBeInTheDocument();
    expect(screen.queryByText(/Structure Revealed:/i)).not.toBeInTheDocument();

    // Revealing full solution unveils the structural pattern card
    fireEvent.click(screen.getByRole('button', { name: /Reveal Full Solution/i }));
    expect(await screen.findByText(/Structure Revealed:/i)).toBeInTheDocument();
    expect(await screen.findByText(/Worked Solution/i)).toBeInTheDocument();
  });
});
