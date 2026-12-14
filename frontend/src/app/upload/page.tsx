"use client";

import { FormEvent, useState } from "react";
import { useRouter } from "next/navigation";
import {
  AlertCircle,
  CheckCircle2,
  FileText,
  GitFork,
  Loader2,
  Sparkles,
  UploadCloud,
} from "lucide-react";
import {
  analyzeStudentProfile,
  extractApiErrorMessage,
  generateRoadmap,
  indexJobRequirements,
} from "@/lib/api";
import { saveSession } from "@/lib/session";

export default function UploadPage() {
  const router = useRouter();

  const [studentId, setStudentId] = useState("");
  const [githubUsername, setGithubUsername] = useState("");
  const [githubRepos, setGithubRepos] = useState("");
  const [targetRole, setTargetRole] = useState("");
  const [resumeFile, setResumeFile] = useState<File | null>(null);

  const [includeJobDescription, setIncludeJobDescription] = useState(false);
  const [companyName, setCompanyName] = useState("");
  const [jobDescription, setJobDescription] = useState("");

  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [isSubmitting, setIsSubmitting] = useState(false);

  const normalizeRoleId = (rawRole: string) =>
    rawRole
      .trim()
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "_")
      .replace(/^_+|_+$/g, "");

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setErrorMessage(null);
    setStatusMessage(null);

    if (!studentId.trim()) {
      setErrorMessage("Please enter a Student ID.");
      return;
    }
    if (!targetRole.trim()) {
      setErrorMessage("Please enter a Target Role.");
      return;
    }
    if (!resumeFile) {
      setErrorMessage("Please upload a PDF or DOCX resume file.");
      return;
    }

    const roleId = normalizeRoleId(targetRole);
    setIsSubmitting(true);

    try {
      setStatusMessage(
        "Parsing resume, extracting Gemini skills, and inspecting GitHub AST..."
      );
      const formData = new FormData();
      formData.append("student_id", studentId.trim());
      formData.append("resume", resumeFile);
      if (githubUsername.trim()) {
        formData.append("github_username", githubUsername.trim());
      }
      if (githubRepos.trim()) {
        formData.append("github_repos", githubRepos.trim());
      }

      const profile = await analyzeStudentProfile(formData);

      if (includeJobDescription && jobDescription.trim().length >= 10) {
        setStatusMessage(
          "Extracting industry skill NERs and indexing text-embedding-004 vectors in Pinecone..."
        );
        await indexJobRequirements({
          role_id: roleId,
          role_title: targetRole.trim(),
          job_description: jobDescription.trim(),
          company: companyName.trim() || undefined,
        });
      }

      setStatusMessage(
        "Querying Pinecone benchmarks, computing NumPy cosine similarity, and building DAG roadmap..."
      );
      const analysis = await generateRoadmap({
        student_id: profile.student_id,
        target_role_id: roleId,
      });

      saveSession({
        studentId: profile.student_id,
        targetRoleId: roleId,
        profile,
        analysis,
      });

      setStatusMessage("Analysis complete! Redirecting to dashboard...");
      router.push("/");
    } catch (err) {
      setErrorMessage(extractApiErrorMessage(err));
      setStatusMessage(null);
    } finally {
      setIsSubmitting(false);
    }
  }

  return (
    <div className="mx-auto max-w-3xl space-y-6">
      <div className="space-y-2">
        <h1 className="text-2xl font-bold tracking-tight text-slate-900">
          Student Profile &amp; Resume Analysis
        </h1>
        <p className="text-sm text-slate-600">
          Upload a student resume (PDF or DOCX) and link GitHub repositories to
          merge Gemini skill extraction with real Python AST verification.
        </p>
      </div>

      <form
        onSubmit={handleSubmit}
        className="space-y-6 rounded-2xl border border-slate-200 bg-white p-6 shadow-sm sm:p-8"
      >
        <div className="grid gap-5 sm:grid-cols-2">
          <div className="space-y-1.5">
            <label
              htmlFor="student-id"
              className="block text-sm font-medium text-slate-700"
            >
              Student ID <span className="text-rose-500">*</span>
            </label>
            <input
              id="student-id"
              type="text"
              required
              value={studentId}
              onChange={(e) => setStudentId(e.target.value)}
              placeholder="e.g. stu_alex_2026"
              className="w-full rounded-lg border border-slate-300 px-3.5 py-2.5 text-sm text-slate-900 placeholder:text-slate-400 focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/20"
            />
          </div>

          <div className="space-y-1.5">
            <label
              htmlFor="github-username"
              className="block text-sm font-medium text-slate-700"
            >
              GitHub Username
            </label>
            <input
              id="github-username"
              type="text"
              value={githubUsername}
              onChange={(e) => setGithubUsername(e.target.value)}
              placeholder="e.g. octocat"
              className="w-full rounded-lg border border-slate-300 px-3.5 py-2.5 text-sm text-slate-900 placeholder:text-slate-400 focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/20"
            />
          </div>
        </div>

        <div className="grid gap-5 sm:grid-cols-2">
          <div className="space-y-1.5">
            <label
              htmlFor="target-role"
              className="block text-sm font-medium text-slate-700"
            >
              Target Role <span className="text-rose-500">*</span>
            </label>
            <input
              id="target-role"
              type="text"
              required
              value={targetRole}
              onChange={(e) => setTargetRole(e.target.value)}
              placeholder="e.g. Backend AI Engineer"
              className="w-full rounded-lg border border-slate-300 px-3.5 py-2.5 text-sm text-slate-900 placeholder:text-slate-400 focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/20"
            />
            {targetRole.trim() && (
              <p className="text-xs text-slate-500">
                Normalized role ID:{" "}
                <code className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-slate-700">
                  {normalizeRoleId(targetRole)}
                </code>
              </p>
            )}
          </div>

          <div className="space-y-1.5">
            <label
              htmlFor="github-repos"
              className="block text-sm font-medium text-slate-700"
            >
              GitHub Repositories (for AST inspection)
            </label>
            <div className="relative">
              <GitFork className="pointer-events-none absolute left-3 top-3 h-4 w-4 text-slate-400" />
              <input
                id="github-repos"
                type="text"
                value={githubRepos}
                onChange={(e) => setGithubRepos(e.target.value)}
                placeholder="owner/repo1, https://github.com/owner/repo2"
                className="w-full rounded-lg border border-slate-300 py-2.5 pl-9 pr-3.5 text-sm text-slate-900 placeholder:text-slate-400 focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/20"
              />
            </div>
          </div>
        </div>

        <div className="space-y-2">
          <label
            htmlFor="resume-upload"
            className="block text-sm font-medium text-slate-700"
          >
            Resume Document (PDF or DOCX){" "}
            <span className="text-rose-500">*</span>
          </label>
          <label
            htmlFor="resume-upload"
            className="flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-300 bg-slate-50/70 px-6 py-8 text-center transition hover:border-indigo-400 hover:bg-indigo-50/40"
          >
            <UploadCloud className="mb-2 h-8 w-8 text-indigo-600" />
            {resumeFile ? (
              <div className="flex items-center gap-2 text-sm font-medium text-indigo-700">
                <FileText className="h-4 w-4" />
                <span>{resumeFile.name}</span>
                <span className="text-xs text-slate-500">
                  ({Math.ceil(resumeFile.size / 1024)} KB)
                </span>
              </div>
            ) : (
              <>
                <p className="text-sm font-medium text-slate-700">
                  Click to choose a `.pdf` or `.docx` resume file
                </p>
                <p className="mt-1 text-xs text-slate-500">
                  Sent directly to FastAPI `/api/v1/profile/analyze`
                </p>
              </>
            )}
            <input
              id="resume-upload"
              type="file"
              accept=".pdf,.docx,.txt,.md"
              className="sr-only"
              onChange={(e) => {
                const file = e.target.files?.[0] ?? null;
                setResumeFile(file);
              }}
            />
          </label>
        </div>

        <div className="rounded-xl border border-slate-200 bg-slate-50 p-4">
          <label className="flex cursor-pointer items-center gap-2.5 text-sm font-medium text-slate-800">
            <input
              type="checkbox"
              checked={includeJobDescription}
              onChange={(e) => setIncludeJobDescription(e.target.checked)}
              className="h-4 w-4 rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
            />
            <span>
              Also index a target Job Description in Pinecone (`/market/index-job`)
            </span>
          </label>

          {includeJobDescription && (
            <div className="mt-4 space-y-3">
              <input
                type="text"
                value={companyName}
                onChange={(e) => setCompanyName(e.target.value)}
                placeholder="Company name (optional)"
                className="w-full rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:border-indigo-500 focus:outline-none"
              />
              <textarea
                rows={4}
                value={jobDescription}
                onChange={(e) => setJobDescription(e.target.value)}
                placeholder="Paste the target job description here for Gemini NER + text-embedding-004 indexing..."
                className="w-full rounded-lg border border-slate-300 bg-white px-3.5 py-2.5 text-sm text-slate-900 placeholder:text-slate-400 focus:border-indigo-500 focus:outline-none"
              />
            </div>
          )}
        </div>

        {statusMessage && (
          <div className="flex items-center gap-2.5 rounded-xl border border-indigo-200 bg-indigo-50 px-4 py-3 text-sm text-indigo-800">
            {isSubmitting ? (
              <Loader2 className="h-4 w-4 shrink-0 animate-spin" />
            ) : (
              <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-600" />
            )}
            <span>{statusMessage}</span>
          </div>
        )}

        {errorMessage && (
          <div className="flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
            <span>{errorMessage}</span>
          </div>
        )}

        <div className="flex items-center justify-end gap-3 pt-2">
          <button
            type="submit"
            disabled={isSubmitting}
            className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-60"
          >
            {isSubmitting ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Sparkles className="h-4 w-4" />
            )}
            <span>
              {isSubmitting ? "Running AI Pipeline..." : "Analyze Profile & Generate Roadmap"}
            </span>
          </button>
        </div>
      </form>
    </div>
  );
}
