import { useRef, type FC } from "react";
import { Globe, X } from "@phosphor-icons/react";
import { useFocusTrap } from "./lib/useFocusTrap";
import { useModalClose } from "./lib/useModalClose";

/**
 * Web privacy & terms page. Factual copy: what is stored, where, and
 * who receives it; the model provider is named; names/emails/phone
 * numbers are stated as sent unredacted. No legal or compliance claims.
 */

/** The default model provider (LLM_BASE_URL can point at another endpoint). */
const MODEL_PROVIDER = "Groq";

export const PrivacyTermsPage: FC<{ onClose: () => void }> = ({ onClose }) => {
  const dialogRef = useRef<HTMLDivElement>(null);
  const closeBtnRef = useRef<HTMLButtonElement>(null);
  const { leaving, requestClose } = useModalClose(onClose);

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
          <h2 id="privacy-title" className="text-[15px] font-semibold text-ink">
            Privacy & terms
          </h2>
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
            <h3 className="text-[13px] font-semibold text-ink mb-1.5 flex items-center gap-1.5">
              <Globe weight="bold" className="w-3.5 h-3.5 text-accent" />
              Privacy
            </h3>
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
                During Step 1 and Step 2 they are sent to your configured model provider (
                {MODEL_PROVIDER} by default, or Gemini, OpenAI, Anthropic, OpenRouter, or a local
                Ollama or LM Studio server on a local backend) configured via per-request headers,
                and names, emails and phone numbers are sent to the provider unredacted as part of
                the request. Retention on the provider side follows the provider&apos;s own terms.
              </li>
              <li>
                When browser storage is available, an anonymous trial identifier
                (<code>canto_client_id</code> on web, <code>cantoClientId</code> in the extension)
                is sent in the <code>X-Canto-Client-Id</code> header on API requests to your
                configured backend (hashed in memory for trial tracking when enabled). Your license
                key (<code>X-Canto-License-Key</code>) is sent only when you enter one and is
                verified directly with Polar without storing a local billing database.
              </li>
              <li>
                In local SQLite mode, Canto stores your resume, job description, Proof Vault
                stories, and run results in the local app&apos;s databases
                (data/profile.sqlite3, data/artifacts/runs.sqlite3, and data/checkpoints/). On a
                stateless hosted backend, Journey chapters and Proof Vault stories stay in browser
                storage (<code>IndexedDB</code> on web, <code>cantoLocalWorkspaceV1</code> in the
                extension) with JSON export/import backup in Settings. An offline license grace
                cache (<code>canto_license_cache</code> / <code>cantoLicenseCache</code>) keeps a
                24-hour SHA-256 fingerprint and active status only, never a duplicate raw key.
              </li>
              <li>
                Tracing is off by default. When enabled (LANGCHAIN_TRACING_V2), traced inputs and
                outputs are sent to LangSmith; emails, phones and registered names are masked there,
                but the resume content itself is still stored in local trace copies (traces/,
                new-traces/, langsmith_export/).
              </li>
              <li>
                The Chrome extension stores your resume, job postings and notes locally and sends
                them only to the backend URL you configure. Clicking &quot;Scan form questions&quot;
                on Greenhouse, Lever, Ashby, Workday, or LinkedIn application pages reads visible
                labels on that click only to draft copy-ready answers in memory (scanned form
                questions are not saved to extension storage or sent to any server), skips hidden,
                sensitive, and CAPTCHA fields, and never auto-fills or submits any form field.
              </li>
            </ul>
            <p className="mt-2">
              To delete everything on the server, go to Settings -&gt; &quot;Delete all server
              data&quot; (or &quot;Delete local Journey &amp; Vault data&quot; in stateless hosted
              mode; the app asks you to type DELETE ALL to confirm). You can clear the web
              app&apos;s browser copy using Settings -&gt; &quot;Forget local data&quot; or your
              browser&apos;s site-clear tools. For privacy or deletion questions, email{" "}
              <a
                href="mailto:cantoapp.support@gmail.com"
                className="text-accent underline underline-offset-2"
              >
                cantoapp.support@gmail.com
              </a>
              .
            </p>
          </section>

          <section>
            <h3 className="text-[13px] font-semibold text-ink mb-1.5">Limitations</h3>
            <p>
              The resume and cover letter shown as results are generated by the model provider.
              Always verify names, dates and numbers before using them. Canto computes an ATS
              keyword overlap score; scores and warnings are advisory, so review the full resume and
              cover letter before sending them to an employer.
            </p>
          </section>

          <section>
            <h3 className="text-[13px] font-semibold text-ink mb-1.5">Terms</h3>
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
