import React, { useRef, useState } from "react";
import {
  FileText,
  Link as LinkIcon,
  UploadSimple,
  X,
  MagnifyingGlass,
  Briefcase,
  WarningCircle,
  CheckCircle,
  CircleNotch,
  BookmarkSimple,
  CaretRight,
} from "@phosphor-icons/react";
import type { ProviderHealth } from "../api";
import type { ResumeProfile } from "../types";
import { formatBytes, formatInt, middleTruncate, plural } from "../lib/format";

/**
 * Inputs panel. Two cards side by side (stacked at panel width): the target
 * job and the candidate resume. The detected-job card lives here so editing
 * happens where the data shows, not in a detached banner.
 */

export interface JobMeta {
  title: string;
  company: string;
}

const THEME_OPTIONS = [
  { id: "classic", label: "Classic" },
  { id: "serif", label: "Serif" },
  { id: "modern", label: "Modern" },
] as const;

interface InputSectionProps {
  jobText: string;
  setJobText: (val: string) => void;
  jobUrl: string;
  setJobUrl: (val: string) => void;
  jobMode: "text" | "url";
  setJobMode: (mode: "text" | "url") => void;
  /** truthy only when a scrape or page message delivered the job posting */
  jobMeta: JobMeta | null;
  setJobMeta: (meta: JobMeta | null) => void;
  resumeText: string;
  setResumeText: (val: string) => void;
  resumeFile: File | null;
  setResumeFile: (file: File | null) => void;
  resumeMode: "upload" | "paste";
  setResumeMode: (mode: "upload" | "paste") => void;
  /** null until health answers; false = the server has no URL allowlist */
  urlImportEnabled: boolean | null;
  allowedJobUrlDomains: string[];
  /** Item 8: edge limits from /api/v1/health (resume + job char caps);
   * undefined until health loads (fallbacks mirror server/config.py). */
  limits?: ProviderHealth["limits"];
  onAnalyze: () => void;
  isProcessing: boolean;
  disabled: boolean;
  onSaveForLater?: () => void;
  isSavingBookmark?: boolean;
  savedChapterTitle?: string | null;
  onClearSavedChapter?: () => void;
  userNotes?: string;
  setUserNotes?: (val: string) => void;
  resumeTheme?: string;
  setResumeTheme?: (theme: string) => void;
  targetPages?: number;
  setTargetPages?: (pages: number) => void;
  onOpenZeroToOneBuilder?: () => void;
  profiles?: ResumeProfile[];
  activeProfileId?: number | null;
  onSelectProfile?: (profile: ResumeProfile) => void;
  onOpenProfilesPanel?: () => void;
  onOpenGrowthDiff?: (profileId: number) => void;
}

/** Mirrors agent/config.py MAX_PDF_BYTES (5 MB) for the client-side gate. */
const MAX_FILE_MB = 5;

export const InputSection: React.FC<InputSectionProps> = ({
  jobText,
  setJobText,
  jobUrl,
  setJobUrl,
  jobMode,
  setJobMode,
  jobMeta,
  setJobMeta,
  resumeText,
  setResumeText,
  resumeFile,
  setResumeFile,
  resumeMode,
  setResumeMode,
  urlImportEnabled,
  allowedJobUrlDomains,
  limits,
  onAnalyze,
  isProcessing,
  disabled,
  onSaveForLater,
  isSavingBookmark = false,
  savedChapterTitle,
  onClearSavedChapter,
  userNotes = "",
  setUserNotes,
  resumeTheme = "classic",
  setResumeTheme,
  targetPages = 0,
  setTargetPages,
  onOpenZeroToOneBuilder,
  profiles = [],
  activeProfileId = null,
  onSelectProfile,
  onOpenProfilesPanel,
  onOpenGrowthDiff,
}) => {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const editResumeBtnRef = useRef<HTMLButtonElement>(null);
  const doneResumeBtnRef = useRef<HTMLButtonElement>(null);
  const [dragActive, setDragActive] = useState(false);
  const [fileError, setFileError] = useState<string | null>(null);
  const locked = disabled || isProcessing;

  const handleDrag = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    if (locked) {
      setDragActive(false);
      return;
    }
    if (e.type === "dragenter" || e.type === "dragover") setDragActive(true);
    else if (e.type === "dragleave") setDragActive(false);
  };

  const acceptFile = (file: File): boolean => {
    const ext = file.name.split(".").pop()?.toLowerCase();
    if (ext !== "pdf" && ext !== "docx") {
      setFileError(`${file.name.slice(0, 60)} isn't a PDF or DOCX file.`);
      return false;
    }
    if (file.size > MAX_FILE_MB * 1024 * 1024) {
      setFileError(`${file.name.slice(0, 40)} is over the ${MAX_FILE_MB} MB limit.`);
      return false;
    }
    setFileError(null);
    setResumeFile(file);
    return true;
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    if (locked) return;
    const file = e.dataTransfer.files?.[0];
    if (file) acceptFile(file);
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (locked) return;
    const file = e.target.files?.[0];
    if (file) acceptFile(file);
    e.target.value = ""; // re-selecting the same file must still fire change
  };

  const wordCount = (text: string) => text.trim().split(/\s+/).filter(Boolean).length;

  const urlImportBlocked = jobMode === "url" && urlImportEnabled === false;
  const urlLooksValid = /^https:\/\//i.test(jobUrl.trim());
  const trimmedJobLen = jobText.trim().length;
  const trimmedResumeLen = resumeText.trim().length;
  const isJobReady =
    jobMode === "text"
      ? trimmedJobLen > 20
      : urlLooksValid && !urlImportBlocked;
  const isResumeReady =
    resumeMode === "upload" ? resumeFile !== null : trimmedResumeLen > 50;
  const [resumeCollapsed, setResumeCollapsed] = useState<boolean>(() => isResumeReady);
  const canSubmit = isJobReady && isResumeReady && !locked;
  const canSaveForLater =
    jobMode === "text" &&
    trimmedJobLen > 20 &&
    !locked &&
    !isSavingBookmark;

  const jobNeedLabel =
    jobMode === "text"
      ? trimmedJobLen > 0 && trimmedJobLen <= 20
        ? `Job description (need ${21 - trimmedJobLen} more chars)`
        : "Job description added"
      : jobUrl.trim() && !urlLooksValid && !urlImportBlocked
        ? "Job URL must start with https://"
        : "Job description added";
  const resumeNeedLabel =
    resumeMode === "paste" && trimmedResumeLen > 0 && trimmedResumeLen <= 50
      ? `Resume (need ${51 - trimmedResumeLen} more chars)`
      : "Resume added";

  const readiness = [
    { ok: isJobReady, label: jobNeedLabel },
    { ok: isResumeReady, label: resumeNeedLabel },
  ];

  const showWritingOptions = Boolean(setUserNotes || setResumeTheme || setTargetPages);
  const showCompactResumeBar = isResumeReady && resumeCollapsed;
  const compactResumeDetail =
    resumeMode === "upload" && resumeFile
      ? resumeFile.name
      : plural(wordCount(resumeText), "word");
  const notesCharLimit = limits?.notes_chars ?? 4000;
  const activeThemeLabel =
    THEME_OPTIONS.find((t) => t.id === resumeTheme)?.label ?? "Classic";
  const activePagesLabel =
    targetPages === 0
      ? "Auto pages"
      : targetPages === 1
        ? "1 page"
        : `${targetPages} pages`;

  return (
    <div className="w-full mb-6">
      {savedChapterTitle && (
        <div
          role="status"
          className="mb-4 px-4 py-2.5 rounded-md2 bg-accent-tint border border-accent/25 flex items-center justify-between gap-3 animate-in motion-reduce:animate-none"
        >
          <span className="text-xs font-medium text-ink min-w-0 truncate">
            Crafting saved chapter: {savedChapterTitle}
          </span>
          <button
            type="button"
            onClick={() => onClearSavedChapter?.()}
            disabled={locked}
            aria-label={`Clear saved chapter ${savedChapterTitle}`}
            className="btn btn-ghost btn-sm min-h-9 shrink-0"
          >
            Clear
          </button>
        </div>
      )}

      {jobMeta && (
        <div className="mb-3 rounded-lg2 bg-surface border border-line overflow-hidden animate-in motion-reduce:animate-none">
          <div className="px-3 py-1.5 bg-accent-tint border-b border-accent/20 flex items-center justify-between gap-2">
            <span className="flex items-center gap-1.5 text-2xs font-semibold text-accent min-w-0">
              <Briefcase weight="bold" className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
              <span className="truncate">
                {jobMeta.company.trim()
                  ? `Clipped from ${jobMeta.company.trim()}`
                  : "Clipped from page"}
              </span>
            </span>
            <button
              type="button"
              onClick={() => setJobMeta(null)}
              disabled={locked}
              aria-label="Clear detected job title and company"
              className="w-8 h-8 inline-flex items-center justify-center rounded-sm2 text-accent hover:bg-raised/60 press-scale cursor-pointer shrink-0 disabled:opacity-40 disabled:cursor-not-allowed"
            >
              <X weight="bold" className="w-4 h-4" />
            </button>
          </div>
          <div className="p-3 grid grid-cols-1 sm:grid-cols-2 gap-2.5">
            <div className="min-w-0">
              <label htmlFor="clipped-job-title" className="field-label">
                Job title
              </label>
              <input
                id="clipped-job-title"
                type="text"
                maxLength={200}
                value={jobMeta.title}
                onChange={(e) => setJobMeta({ ...jobMeta, title: e.target.value })}
                disabled={locked}
                placeholder="Job title"
                className="input input-sm min-w-0"
              />
            </div>
            <div className="min-w-0">
              <label htmlFor="clipped-job-company" className="field-label">
                Company
              </label>
              <input
                id="clipped-job-company"
                type="text"
                maxLength={200}
                value={jobMeta.company}
                onChange={(e) => setJobMeta({ ...jobMeta, company: e.target.value })}
                disabled={locked}
                placeholder="Company"
                className="input input-sm min-w-0"
              />
            </div>
          </div>
        </div>
      )}

      <div className="w-full grid grid-cols-1 md:grid-cols-2 gap-4">
        {/* 1. Target job card */}
        <section className="panel p-4 flex flex-col" aria-label="Job description input">
          <div className="flex flex-wrap items-start justify-between gap-2 mb-3">
            <div>
              <h2 className="text-sm font-semibold text-ink">Target job</h2>
              <p className="text-2xs text-ink-3 mt-0.5">What you are applying for</p>
            </div>
            <div
              className="flex items-center p-0.5 rounded-md2 bg-inset border border-line shrink-0"
              role="group"
              aria-label="Job input mode"
            >
              <button
                type="button"
                onClick={() => setJobMode("text")}
                disabled={locked}
                aria-pressed={jobMode === "text"}
                className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded-sm2 text-2xs font-medium whitespace-nowrap transition-colors cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed ${
                  jobMode === "text" ? "bg-raised text-ink shadow-card" : "text-ink-3 hover:text-ink"
                }`}
              >
                <FileText weight="bold" className="w-3 h-3 shrink-0" aria-hidden="true" />
                <span>Paste text</span>
              </button>
              <button
                type="button"
                onClick={() => setJobMode("url")}
                disabled={locked}
                aria-pressed={jobMode === "url"}
                className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded-sm2 text-2xs font-medium whitespace-nowrap transition-colors cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed ${
                  jobMode === "url" ? "bg-raised text-ink shadow-card" : "text-ink-3 hover:text-ink"
                }`}
              >
                <LinkIcon weight="bold" className="w-3 h-3 shrink-0" aria-hidden="true" />
                <span>Job URL</span>
              </button>
            </div>
          </div>

          {jobMode === "text" ? (
            <div className="flex-1 flex flex-col">
              <label htmlFor="job-description-textarea" className="field-label">
                Job responsibilities and qualifications
              </label>
              <textarea
                id="job-description-textarea"
                rows={5}
                value={jobText}
                onChange={(e) => setJobText(e.target.value)}
                placeholder="Paste the full job posting here (requirements, responsibilities, tech stack)..."
                disabled={locked}
                maxLength={limits?.job_chars ?? 6000}
                className="input font-sans resize-y min-h-[7.5rem] md:min-h-[12.5rem]"
                aria-describedby="job-wordcount job-limit"
              />
              <div className="flex justify-between items-center mt-1.5 text-2xs text-ink-3 font-sans tabular-nums">
                <span id="job-wordcount">
                  {trimmedJobLen > 0 ? plural(wordCount(jobText), "word") : "Empty"}
                </span>
                {jobText && (
                  <button
                    type="button"
                    onClick={() => setJobText("")}
                    disabled={locked}
                    className="hover:text-ink transition-colors px-2 min-h-7 inline-flex items-center rounded-sm2 cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
                  >
                    Clear
                  </button>
                )}
              </div>
              {/* Item 8: show the allowed character count for the job field. */}
              <p id="job-limit" className="text-2xs text-ink-3 mt-1 font-sans tabular-nums">
                Job description limit: {formatInt(limits?.job_chars ?? 6000)} characters
              </p>
            </div>
          ) : (
            <div className="py-2">
              <label htmlFor="job-url-input" className="field-label">
                Public job posting URL
              </label>
              <input
                id="job-url-input"
                type="url"
                inputMode="url"
                maxLength={2048}
                value={jobUrl}
                onChange={(e) => setJobUrl(e.target.value)}
                placeholder="https://boards.greenhouse.io/company/jobs/12345"
                disabled={locked}
                className="input font-sans"
              />
              {urlImportEnabled === false ? (
                <p
                  role="status"
                  className="flex items-start gap-1.5 mt-2 text-2xs text-warn leading-relaxed"
                >
                  <WarningCircle weight="bold" className="w-3.5 h-3.5 shrink-0 mt-px" aria-hidden="true" />
                  <span>
                    URL import is disabled on this server. Paste the job description
                    instead, or set <code>ALLOWED_JOB_URL_DOMAINS</code>{" "}
                    on the backend and restart it.
                  </span>
                </p>
              ) : urlImportEnabled === true ? (
                <p className="text-2xs text-ink-3 mt-2 leading-relaxed">
                  HTTPS job URLs only. Allowlisted domains:{" "}
                  <span className="font-sans break-words [overflow-wrap:anywhere]">
                    {allowedJobUrlDomains.length > 0
                      ? allowedJobUrlDomains.join(", ")
                      : "none"}
                  </span>
                </p>
              ) : (
                <p className="text-2xs text-ink-3 mt-2 leading-relaxed">
                  HTTPS job URLs from the server's allowlist only.
                </p>
              )}
            </div>
          )}
        </section>

        {/* 2. Resume card (collapses to a compact bar on narrow side panels when ready) */}
        {showCompactResumeBar && (
          <div className="md:hidden px-3.5 py-2.5 rounded-lg2 bg-surface border border-line flex items-center justify-between gap-2">
            <div className="flex items-center gap-2 min-w-0">
              <CheckCircle weight="fill" className="w-4 h-4 text-ok shrink-0" aria-hidden="true" />
              <span className="text-xs font-semibold text-ink shrink-0">Baseline resume ready</span>
              <span className="text-2xs text-ink-3 font-sans tabular-nums truncate">
                {compactResumeDetail}
              </span>
            </div>
            <button
              ref={editResumeBtnRef}
              type="button"
              onClick={() => {
                setResumeCollapsed(false);
                window.requestAnimationFrame(() => doneResumeBtnRef.current?.focus());
              }}
              aria-expanded={false}
              aria-controls="resume-input-panel"
              className="btn btn-ghost btn-sm min-h-8 shrink-0"
            >
              Edit
            </button>
          </div>
        )}
        <section
          id="resume-input-panel"
          className={`panel p-4 flex-col ${showCompactResumeBar ? "hidden md:flex" : "flex"}`}
          aria-label="Resume input"
        >
          <div className="flex flex-wrap items-start justify-between gap-2 mb-3">
            <div>
              <h2 className="text-sm font-semibold text-ink">Your resume</h2>
              <p className="text-2xs text-ink-3 mt-0.5">The honest baseline</p>
            </div>
            <div className="flex items-center gap-1.5 shrink-0">
              {isResumeReady && (
                <button
                  ref={doneResumeBtnRef}
                  type="button"
                  onClick={() => {
                    setResumeCollapsed(true);
                    window.requestAnimationFrame(() => editResumeBtnRef.current?.focus());
                  }}
                  aria-expanded={true}
                  aria-controls="resume-input-panel"
                  className="md:hidden btn btn-ghost btn-sm min-h-8 shrink-0"
                >
                  Done
                </button>
              )}
              <div
                className="flex items-center p-0.5 rounded-md2 bg-inset border border-line shrink-0"
                role="group"
                aria-label="Resume input mode"
              >
              <button
                type="button"
                onClick={() => setResumeMode("upload")}
                disabled={locked}
                aria-pressed={resumeMode === "upload"}
                className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded-sm2 text-2xs font-medium whitespace-nowrap transition-colors cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed ${
                  resumeMode === "upload" ? "bg-raised text-ink shadow-card" : "text-ink-3 hover:text-ink"
                }`}
              >
                <UploadSimple weight="bold" className="w-3 h-3 shrink-0" aria-hidden="true" />
                <span>Upload</span>
              </button>
              <button
                type="button"
                onClick={() => setResumeMode("paste")}
                disabled={locked}
                aria-pressed={resumeMode === "paste"}
                className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded-sm2 text-2xs font-medium whitespace-nowrap transition-colors cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed ${
                  resumeMode === "paste" ? "bg-raised text-ink shadow-card" : "text-ink-3 hover:text-ink"
                }`}
              >
                <FileText weight="bold" className="w-3 h-3 shrink-0" aria-hidden="true" />
                <span>Paste text</span>
              </button>
            </div>
            </div>
          </div>

          {profiles.length > 0 && onSelectProfile && (
            <div className="mb-3 pb-3 border-b border-line flex flex-wrap items-end gap-2">
              <div className="flex-1 min-w-[10rem] space-y-1">
                <label htmlFor="craft-master-profile-select" className="field-label">
                  Master resume profile
                </label>
                <select
                  id="craft-master-profile-select"
                  disabled={locked}
                  value={activeProfileId ?? ""}
                  onChange={(e) => {
                    const id = Number(e.target.value);
                    const picked = profiles.find((p) => p.id === id);
                    if (picked) onSelectProfile(picked);
                  }}
                  className="input input-sm"
                >
                  <option value="">Custom / pasted resume</option>
                  {profiles.map((profile) => (
                    <option key={profile.id} value={profile.id}>
                      {profile.name}{profile.is_default ? " (default)" : ""}
                    </option>
                  ))}
                </select>
              </div>
              {onOpenProfilesPanel && (
                <button
                  type="button"
                  disabled={locked}
                  onClick={onOpenProfilesPanel}
                  className="btn btn-secondary btn-sm min-h-9 shrink-0"
                >
                  Manage profiles
                </button>
              )}
              {activeProfileId !== null && onOpenGrowthDiff && (
                <button
                  type="button"
                  disabled={locked}
                  onClick={() => onOpenGrowthDiff(activeProfileId)}
                  className="btn btn-ghost btn-sm min-h-9 shrink-0 text-accent"
                >
                  Growth diff
                </button>
              )}
            </div>
          )}

          {resumeMode === "upload" ? (
            <div>
              <label htmlFor="resume-file-input" className="field-label">
                Resume document (PDF or DOCX, up to {MAX_FILE_MB} MB)
              </label>
              <input
                id="resume-file-input"
                ref={fileInputRef}
                type="file"
                tabIndex={-1}
                disabled={locked}
                accept=".pdf,.docx,application/pdf,application/vnd.openxmlformats-officedocument.wordprocessingml.document"
                onChange={handleFileChange}
                className="sr-only"
              />
              {resumeFile ? (
                <div className="p-3 rounded-md2 bg-inset border border-accent/30 flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2.5 min-w-0">
                    <div className="w-9 h-9 rounded-sm2 bg-accent-tint border border-accent/20 flex items-center justify-center text-accent shrink-0">
                      <FileText weight="bold" className="w-4 h-4" aria-hidden="true" />
                    </div>
                    <div className="min-w-0">
                      <p className="text-xs font-medium text-ink truncate" title={resumeFile.name}>
                        {middleTruncate(resumeFile.name, 42)}
                      </p>
                      <p className="text-2xs text-ink-3 font-sans tabular-nums mt-0.5">
                        {formatBytes(resumeFile.size)}
                      </p>
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={() => {
                      setResumeFile(null);
                      setFileError(null);
                    }}
                    aria-label={`Remove file ${resumeFile.name}`}
                    disabled={locked}
                    className="w-9 h-9 inline-flex items-center justify-center rounded-sm2 text-ink-3 hover:text-danger hover:bg-danger-tint press-scale cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed shrink-0"
                  >
                    <X weight="bold" className="w-4 h-4" />
                  </button>
                </div>
              ) : (
                <button
                  type="button"
                  onClick={() => fileInputRef.current?.click()}
                  onDragEnter={handleDrag}
                  onDragLeave={handleDrag}
                  onDragOver={handleDrag}
                  onDrop={handleDrop}
                  disabled={locked}
                  aria-describedby={fileError ? "resume-file-error" : "resume-upload-hint"}
                  className={`w-full border-2 border-dashed rounded-md2 px-4 py-8 flex flex-col items-center justify-center text-center cursor-pointer transition-colors disabled:opacity-50 disabled:cursor-not-allowed ${
                    dragActive
                      ? "border-accent bg-accent-tint"
                      : "border-line hover:border-line-strong bg-inset"
                  }`}
                >
                  <div className="w-10 h-10 rounded-md2 bg-raised border border-line flex items-center justify-center text-accent mb-2.5">
                    <UploadSimple weight="bold" className="w-4.5 h-4.5" aria-hidden="true" />
                  </div>
                  <p className="text-xs font-medium text-ink">Click to browse, or drop the file here</p>
                  <p id="resume-upload-hint" className="text-2xs text-ink-3 mt-1 font-sans tabular-nums">
                    PDF or DOCX, max {MAX_FILE_MB} MB
                  </p>
                </button>
              )}
              {fileError && (
                <p id="resume-file-error" role="alert" className="flex items-start gap-1.5 mt-2 text-2xs text-danger leading-relaxed">
                  <WarningCircle weight="bold" className="w-3.5 h-3.5 shrink-0 mt-px" aria-hidden="true" />
                  {fileError}
                </p>
              )}
            </div>
          ) : (
            <div className="flex-1 flex flex-col">
              <label htmlFor="resume-markdown-textarea" className="field-label">
                Resume content (markdown or plain text)
              </label>
              <textarea
                id="resume-markdown-textarea"
                rows={6}
                value={resumeText}
                onChange={(e) => setResumeText(e.target.value)}
                placeholder="Paste your resume here (sections, bullets, skills, education)..."
                disabled={locked}
                maxLength={limits?.resume_chars ?? 12000}
                className="input font-sans resize-y min-h-[8.5rem] md:min-h-[12.5rem]"
                aria-describedby="resume-wordcount resume-limit"
              />
              <div className="flex justify-between items-center mt-1.5 text-2xs text-ink-3 font-sans tabular-nums">
                <span id="resume-wordcount">
                  {trimmedResumeLen > 0 ? plural(wordCount(resumeText), "word") : "Empty"}
                </span>
                {resumeText && (
                  <button
                    type="button"
                    onClick={() => setResumeText("")}
                    disabled={locked}
                    className="hover:text-ink transition-colors px-2 min-h-7 inline-flex items-center rounded-sm2 cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
                  >
                    Clear
                  </button>
                )}
              </div>
              {/* Item 8: show the allowed character count for the resume field. */}
              <p id="resume-limit" className="text-2xs text-ink-3 font-sans tabular-nums mt-1">
                Resume limit: {formatInt(limits?.resume_chars ?? 12000)} characters
              </p>
            </div>
          )}
          {(onOpenZeroToOneBuilder || (profiles.length === 0 && onOpenProfilesPanel)) && (
            <div className="mt-3 pt-2.5 border-t border-line flex flex-wrap items-center justify-between gap-2">
              {onOpenZeroToOneBuilder ? (
                <button
                  type="button"
                  onClick={onOpenZeroToOneBuilder}
                  disabled={locked}
                  className="btn btn-ghost btn-sm min-h-9 text-accent px-2 -ml-2"
                >
                  No resume yet? Build your first
                </button>
              ) : (
                <span />
              )}
              {profiles.length === 0 && onOpenProfilesPanel && (
                <button
                  type="button"
                  onClick={onOpenProfilesPanel}
                  disabled={locked}
                  className="btn btn-ghost btn-sm min-h-9 text-ink-2"
                >
                  Save as Master Profile
                </button>
              )}
            </div>
          )}
        </section>
      </div>

      {/* Action row: readiness checklist, bookmark-first Save for later, and primary Step 1 CTA */}
      <div className="mt-3 pt-3 border-t border-line flex flex-col sm:flex-row sm:items-center justify-between gap-2.5">
        <div className="space-y-1 min-w-0">
          <ul className="flex flex-wrap items-center gap-x-3 gap-y-1" aria-label="Ready to run">
            {readiness.map((r) => (
              <li key={r.label} className="flex items-center gap-1 text-2xs">
                <CheckCircle
                  weight="bold"
                  className={`w-3 h-3 shrink-0 ${r.ok ? "text-ok" : "text-ink-3/60"}`}
                  aria-hidden="true"
                />
                <span className={r.ok ? "text-ink-2" : "text-ink-3"}>{r.label}</span>
              </li>
            ))}
          </ul>
          {onSaveForLater && jobMode === "url" && (
            <p className="text-2xs text-ink-3 leading-relaxed">
              Paste posting text to save for later.
            </p>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2 w-full sm:w-auto shrink-0">
          {onSaveForLater && (
            <button
              type="button"
              onClick={onSaveForLater}
              disabled={!canSaveForLater}
              className="btn btn-secondary min-h-10 shrink-0"
            >
              <BookmarkSimple weight="bold" className="w-4 h-4 shrink-0" aria-hidden="true" />
              <span>{isSavingBookmark ? "Saving..." : "Save for later"}</span>
            </button>
          )}
          <button
            type="button"
            onClick={onAnalyze}
            disabled={!canSubmit}
            className="btn btn-primary min-h-10 flex-1 sm:flex-initial justify-center"
          >
            {isProcessing ? (
              <>
                <CircleNotch weight="bold" className="w-3.5 h-3.5 animate-spin-slow shrink-0" aria-hidden="true" />
                <span>Scanning gaps...</span>
              </>
            ) : (
              <>
                <MagnifyingGlass weight="bold" className="w-4 h-4 shrink-0" aria-hidden="true" />
                <span>Analyze &amp; check fit</span>
              </>
            )}
          </button>
        </div>
      </div>

      {/* Quiet collapsible writing options */}
      {showWritingOptions && (
        <details className="panel p-4 mt-4 group">
          <summary className="flex flex-wrap items-center justify-between gap-2 cursor-pointer select-none list-none [&::-webkit-details-marker]:hidden">
            <span className="inline-flex items-center gap-1.5 text-sm font-semibold text-ink">
              <CaretRight
                weight="bold"
                className="w-3.5 h-3.5 text-ink-3 transition-transform duration-150 ease-[var(--ease-out)] group-open:rotate-90 motion-reduce:transition-none"
                aria-hidden="true"
              />
              <span>Writing options</span>
            </span>
            <span className="text-2xs text-ink-3 font-sans tabular-nums">
              {activeThemeLabel} look · {activePagesLabel} · {formatInt(notesCharLimit)} char limit
            </span>
          </summary>

          <div className="mt-4 pt-4 border-t border-line space-y-4">
            {(setResumeTheme || setTargetPages) && (
              <div className="flex flex-wrap items-end gap-4">
                {setResumeTheme && (
                  <div>
                    <label htmlFor="resume-theme" className="field-label">
                      Resume look
                    </label>
                    <select
                      id="resume-theme"
                      value={resumeTheme}
                      onChange={(e) => setResumeTheme(e.target.value)}
                      disabled={locked}
                      className="input input-sm !w-auto min-w-[9rem] pr-7"
                    >
                      {THEME_OPTIONS.map((t) => (
                        <option key={t.id} value={t.id}>
                          {t.label}
                        </option>
                      ))}
                    </select>
                  </div>
                )}
                {setTargetPages && (
                  <div>
                    <label htmlFor="page-target" className="field-label">
                      Page limit
                    </label>
                    <select
                      id="page-target"
                      value={targetPages}
                      onChange={(e) => setTargetPages(Number(e.target.value))}
                      disabled={locked}
                      className="input input-sm !w-auto min-w-[10.5rem] pr-7"
                    >
                      <option value={0}>Auto (match input)</option>
                      <option value={1}>1 page</option>
                      <option value={2}>2 pages</option>
                    </select>
                  </div>
                )}
              </div>
            )}

            {setUserNotes && (
              <div>
                <label htmlFor="optimizer-notes" className="field-label">
                  Starting notes <span className="font-normal text-ink-3">(optional)</span>
                </label>
                <p id="optimizer-notes-help" className="text-2xs text-ink-3 leading-relaxed max-w-[65ch] mb-2">
                  Projects or experience that prove a missing skill, tools to emphasize, or details to leave out. Saved locally until you erase it in Settings or Reset.
                </p>
                <textarea
                  id="optimizer-notes"
                  value={userNotes}
                  onChange={(e) => setUserNotes(e.target.value)}
                  rows={3}
                  maxLength={notesCharLimit}
                  aria-describedby="optimizer-notes-help optimizer-notes-limit"
                  disabled={locked}
                  placeholder={`e.g. "Built an n8n workflow cutting delivery errors 30%" or "Do not feature MCP, no hands-on experience."`}
                  className="input font-sans resize-y"
                />
                <p
                  id="optimizer-notes-limit"
                  className="text-2xs text-ink-3 mt-1 font-sans tabular-nums"
                >
                  {formatInt(userNotes.length)} / {formatInt(notesCharLimit)} characters
                </p>
              </div>
            )}
          </div>
        </details>
      )}
    </div>
  );
};
