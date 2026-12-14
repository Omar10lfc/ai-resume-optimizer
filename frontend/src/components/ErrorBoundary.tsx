import { Component } from "react";
import type { ErrorInfo, ReactNode } from "react";
import { CantoMark } from "./CantoMark";

interface ErrorBoundaryProps {
  children: ReactNode;
}

interface ErrorBoundaryState {
  hasError: boolean;
}

/**
 * Top-level render boundary catching unexpected UI crashes with a calm recovery card.
 */
export class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  state: ErrorBoundaryState = { hasError: false };

  static getDerivedStateFromError(): ErrorBoundaryState {
    return { hasError: true };
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error("Canto render error:", error, info);
  }

  render(): ReactNode {
    if (!this.state.hasError) {
      return this.props.children;
    }

    return (
      <main className="min-h-[100dvh] bg-canvas text-ink flex items-center justify-center px-4">
        <section
          role="alert"
          aria-labelledby="canto-error-title"
          className="panel p-6 sm:p-8 max-w-md w-full"
        >
          <CantoMark size={32} />
          <h1 id="canto-error-title" className="canto-h1 font-serif text-ink mt-4">
            Something went wrong.
          </h1>
          <p className="mt-2 text-ink-2 text-[0.9375rem] leading-relaxed">
            Your saved drafts and settings are still intact. Reload to pick back up.
          </p>
          <button
            type="button"
            onClick={() => window.location.reload()}
            className="btn btn-primary mt-5"
          >
            Reload Canto
          </button>
        </section>
      </main>
    );
  }
}
