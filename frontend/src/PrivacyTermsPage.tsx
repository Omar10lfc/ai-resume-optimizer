import { useCallback, useEffect, useRef, useState, type FC } from "react";
import { Globe, X } from "@phosphor-icons/react";
import { useFocusTrap } from "./lib/useFocusTrap";

/**
 * Web privacy & terms page. Factual copy: what is stored, where, and
 * who receives it; the model provider is named; names/emails/phone
 * numbers are stated as sent unredacted. No legal or compliance claims.
 */

/** The default model provider (LLM_BASE_URL can point at another endpoint). */
const MODEL_PROVIDER = "Groq";

export const PrivacyTermsPage: FC<{ onClose: () => void }> = ({ onClose }) => {
  const [leaving, setLeaving] = useState(false);
  const leavingRef = useRef(false);
  const closeTimerRef = useRef<number | null>(null);
  const dialogRef = useRef<HTMLDivElement>(null);
  const closeBtnRef = useRef<HTMLButtonElement>(null);
  const onCloseRef = useRef(onClose);

  useEffect(() => {
    onCloseRef.current = onClose;
  }, [onClose]);

  useEffect(() => {
    return () => {
      if (closeTimerRef.current !== null) {
        window.clearTimeout(closeTimerRef.current);
      }
    };
  }, []);

  const requestClose = useCallback(() => {
    if (leavingRef.current) return;
    leavingRef.current = true;
    setLeaving(true);
    if (closeTimerRef.current !== null) {
      window.clearTimeout(closeTimerRef.current);
    }
    closeTimerRef.current = window.setTimeout(() => {
      closeTimerRef.current = null;
      onCloseRef.current();
    }, 160);
  }, []);

  useFocusTrap(true, dialogRef, requestClose, closeBtnRef);

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4">
      <button
        type="button"
        tabIndex={-1}
        aria-label="Close privacy & terms"
        onClick={requestClose}
        data-leaving={leaving ? "true" : undefined}
        className="modal-backdrop fixed inset-0 bg-black/50 backdrop-blur-sm cursor-default"
      />
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby="privacy-title"
        tabIndex={-1}
        data-leaving={leaving ? "true" : undefined}
        className="modal-panel relative z-10 panel w-full max-w-2xl p-5 shadow-pop max-h-[90dvh] overflow-y-auto"
      >
        <div className="flex items-center justify-between pb-3 border-b border-line mb-4">
          <h1 id="privacy-title" className="text-[15px] font-semibold text-ink">
            Privacy & terms
          </h1>
          <button
            ref={closeBtnRef}
            type="button"
            onClick={requestClose}
            aria-label="Close privacy & terms"
            className="w-9 h-9 flex items-center justify-center rounded-sm2 text-ink-3 hover:text-ink hover:bg-raised-hover press-scale cursor-pointer"
          >
            <X weight="bold" className="w-4.5 h-4.5" />
          </button>
        </div>

        <div className="text-sm leading-relaxed text-ink space-y-4 max-w-[65ch]">
          <section>
            <h2 className="text-[13px] font-semibold text-ink mb-1.5 flex items-center gap-1.5">
              <Globe weight="bold" className="w-3.5 h-3.5 text-accent" />
              Privacy
            </h2>
            <p className="mb-2">
              Canto processes your resume and job postings for you. This page describes what is
              stored, where, and who receives it:
            </p>
            <ul className="list-disc pl-5 space-y-1.5">
              <li>
                You provide a resume and a job description (optionally with notes, Proof Vault
                stories, or a resume file upload).
              </li>
              <li>
                During Step 1 and Step 2 they are sent to the model provider ({MODEL_PROVIDER} by
                default), and names, emails and phone numbers are sent to the provider unredacted as
                part of the request. Retention on the provider side follows the provider's own
                terms.
              </li>
              <li>
                Canto stores your resume, job description, Proof Vault stories, and run results in
                the local app's databases: application history and Proof Vault stories
                (data/profile.sqlite3), the recent-run ledger (data/artifacts/runs.sqlite3), and
                session checkpoints (data/checkpoints/). The web app also keeps a copy of your resume
                in browser local storage.
              </li>
              <li>
                Tracing is off by default. When enabled (LANGCHAIN_TRACING_V2), traced inputs and
                outputs are sent to LangSmith; emails, phones and registered names are masked there,
                but the resume content itself is still stored in local trace copies (traces/,
                new-traces/, langsmith_export/).
              </li>
              <li>
                The Chrome extension stores your resume, job postings and notes locally and sends
                them only to the backend URL you configure.
              </li>
            </ul>
            <p className="mt-2">
              To delete everything on the server, go to Settings -&gt; "Delete all server data"
              (the app asks you to type DELETE ALL to confirm). You can clear the web app's browser
              copy using Settings -&gt; "Forget local data" or your browser's site-clear tools.
            </p>
          </section>

          <section>
            <h2 className="text-[13px] font-semibold text-ink mb-1.5">Limitations</h2>
            <p>
              The resume and cover letter shown as results are generated by the model provider.
              Always verify names, dates and numbers before using them. Canto computes an ATS
              keyword overlap score; scores and warnings are advisory, so review the full resume and
              cover letter before sending them to an employer.
            </p>
          </section>

          <section>
            <h2 className="text-[13px] font-semibold text-ink mb-1.5">Terms</h2>
            <p>
              You can submit any resume and job description you choose. Canto does not guarantee the
              accuracy, completeness or suitability of its output for your purposes; the output is
              AI-generated text and should be reviewed. Submitting data means you accept the sending
              and storage described above.
            </p>
          </section>

          <div className="pt-3 border-t border-line mt-4">
            <button type="button" onClick={requestClose} className="btn btn-primary btn-sm min-h-9">
              Close
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
