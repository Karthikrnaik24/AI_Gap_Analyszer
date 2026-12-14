"use client";

import { FormEvent, useEffect, useMemo, useState } from "react";
import Link from "next/link";
import {
  AlertCircle,
  ArrowRight,
  Code2,
  Compass,
  FileBadge,
  Loader2,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  Target,
} from "lucide-react";
import {
  Legend,
  PolarAngleAxis,
  PolarGrid,
  PolarRadiusAxis,
  Radar,
  RadarChart,
  ResponsiveContainer,
  Tooltip,
} from "recharts";
import {
  extractApiErrorMessage,
  generateRoadmap,
  getStudentProfile,
  type MentorGapAnalysisResult,
  type MergedSkill,
  type StudentProfileDocument,
} from "@/lib/api";
import { loadSession, saveSession } from "@/lib/session";

type SkillFilter = "all" | "code_verified" | "resume_only";

interface RadarDatum {
  skill: string;
  studentVerified: number;
  industryDemand: number;
}

export default function AnalyticsDashboardPage() {
  const [studentIdInput, setStudentIdInput] = useState("");
  const [targetRoleInput, setTargetRoleInput] = useState("");
  const [profile, setProfile] = useState<StudentProfileDocument | null>(null);
  const [analysis, setAnalysis] = useState<MentorGapAnalysisResult | null>(null);
  const [skillFilter, setSkillFilter] = useState<SkillFilter>("all");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const session = loadSession();
    if (session.studentId) setStudentIdInput(session.studentId);
    if (session.targetRoleId) setTargetRoleInput(session.targetRoleId);
    if (session.profile) setProfile(session.profile);
    if (session.analysis) setAnalysis(session.analysis);
  }, []);

  async function handleRefreshFromBackend(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError(null);
    if (!studentIdInput.trim() || !targetRoleInput.trim()) {
      setError("Enter both a Student ID and Target Role ID to query the backend.");
      return;
    }

    setLoading(true);
    try {
      const sid = studentIdInput.trim();
      const rid = targetRoleInput.trim();
      const [fetchedProfile, generatedAnalysis] = await Promise.all([
        getStudentProfile(sid),
        generateRoadmap({ student_id: sid, target_role_id: rid }),
      ]);
      setProfile(fetchedProfile);
      setAnalysis(generatedAnalysis);
      saveSession({
        studentId: sid,
        targetRoleId: rid,
        profile: fetchedProfile,
        analysis: generatedAnalysis,
      });
    } catch (err) {
      setError(extractApiErrorMessage(err));
    } finally {
      setLoading(false);
    }
  }

  const radarData = useMemo<RadarDatum[]>(() => {
    if (!profile && !analysis) return [];

    const bySkill = new Map<string, RadarDatum>();

    for (const skill of profile?.skills ?? []) {
      const isCodeBacked =
        skill.verification_status === "verified_by_code" ||
        skill.verification_status === "discovered_in_code";
      const studentScore = Math.round(
        (isCodeBacked ? skill.merged_confidence : skill.resume_confidence * 0.65) * 100
      );
      bySkill.set(skill.skill_id, {
        skill: skill.display_name,
        studentVerified: studentScore,
        industryDemand: analysis?.matched_skills.includes(skill.skill_id) ? 85 : 40,
      });
    }

    for (const gap of [
      ...(analysis?.critical_gaps ?? []),
      ...(analysis?.moderate_gaps ?? []),
    ]) {
      const existing = bySkill.get(gap.skill_id);
      const demand = Math.round(gap.importance_weight * 100);
      const coverage = Math.round(gap.effective_coverage * 100);
      if (existing) {
        existing.industryDemand = Math.max(existing.industryDemand, demand);
        existing.studentVerified = Math.max(existing.studentVerified, coverage);
      } else {
        bySkill.set(gap.skill_id, {
          skill: gap.skill_name,
          studentVerified: coverage,
          industryDemand: demand,
        });
      }
    }

    return Array.from(bySkill.values()).slice(0, 8);
  }, [profile, analysis]);

  const filteredSkills = useMemo<MergedSkill[]>(() => {
    const list = profile?.skills ?? [];
    if (skillFilter === "code_verified") {
      return list.filter(
        (s) =>
          s.verification_status === "verified_by_code" ||
          s.verification_status === "discovered_in_code"
      );
    }
    if (skillFilter === "resume_only") {
      return list.filter((s) => s.verification_status === "resume_only");
    }
    return list;
  }, [profile, skillFilter]);

  const codeVerifiedCount =
    profile?.skills.filter(
      (s) =>
        s.verification_status === "verified_by_code" ||
        s.verification_status === "discovered_in_code"
    ).length ?? 0;

  const resumeOnlyCount =
    profile?.skills.filter((s) => s.verification_status === "resume_only").length ?? 0;

  const readinessPercent = analysis
    ? Math.round(analysis.overall_readiness_score * 100)
    : null;

  return (
    <div className="space-y-8">
      <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            Skill Gap Analytics Dashboard
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            Live NumPy cosine similarity readiness, AST code-verified skill evidence,
            and Pinecone industry demand comparison.
          </p>
        </div>

        <form
          onSubmit={handleRefreshFromBackend}
          className="flex flex-wrap items-center gap-2"
        >
          <input
            type="text"
            value={studentIdInput}
            onChange={(e) => setStudentIdInput(e.target.value)}
            placeholder="Student ID"
            aria-label="Student ID"
            className="w-40 rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:border-indigo-500 focus:outline-none"
          />
          <input
            type="text"
            value={targetRoleInput}
            onChange={(e) => setTargetRoleInput(e.target.value)}
            placeholder="Target Role ID"
            aria-label="Target Role ID"
            className="w-44 rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:border-indigo-500 focus:outline-none"
          />
          <button
            type="submit"
            disabled={loading}
            className="inline-flex items-center gap-2 rounded-lg bg-slate-900 px-3.5 py-2 text-sm font-medium text-white transition hover:bg-slate-800 disabled:opacity-60"
          >
            {loading ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <RefreshCw className="h-4 w-4" />
            )}
            <span>Load Live Data</span>
          </button>
        </form>
      </div>

      {error && (
        <div className="flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
          <span>{error}</span>
        </div>
      )}

      {!profile && !analysis ? (
        <div className="rounded-2xl border border-dashed border-slate-300 bg-white p-12 text-center shadow-sm">
          <Sparkles className="mx-auto mb-3 h-10 w-10 text-indigo-600" />
          <h2 className="text-lg font-semibold text-slate-900">
            No Student Analysis Loaded Yet
          </h2>
          <p className="mx-auto mt-2 max-w-md text-sm text-slate-600">
            Upload a PDF/DOCX resume and GitHub repositories on the Upload page,
            or enter an existing Student ID &amp; Target Role ID above to fetch live
            results from MongoDB and Pinecone.
          </p>
          <div className="mt-6 flex justify-center gap-3">
            <Link
              href="/upload"
              className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white shadow-sm hover:bg-indigo-700"
            >
              <span>Go to Profile Upload</span>
              <ArrowRight className="h-4 w-4" />
            </Link>
          </div>
        </div>
      ) : (
        <>
          {/* Summary KPI Cards */}
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                  Cosine Readiness Score
                </span>
                <Target className="h-4 w-4 text-indigo-600" />
              </div>
              <p className="mt-3 text-3xl font-bold text-slate-900">
                {readinessPercent !== null ? `${readinessPercent}%` : "—"}
              </p>
              <div className="mt-3 h-2 w-full overflow-hidden rounded-full bg-slate-100">
                <div
                  className="h-full rounded-full bg-indigo-600 transition-all"
                  style={{ width: `${readinessPercent ?? 0}%` }}
                />
              </div>
              <p className="mt-2 text-xs text-slate-500">
                Threshold: {analysis ? `${Math.round(analysis.similarity_threshold * 100)}%` : "72%"} cosine similarity
              </p>
            </div>

            <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                  AST Code-Verified Skills
                </span>
                <Code2 className="h-4 w-4 text-emerald-600" />
              </div>
              <p className="mt-3 text-3xl font-bold text-emerald-700">
                {codeVerifiedCount}
              </p>
              <p className="mt-2 text-xs text-slate-500">
                Backed by GitHub AST inspection ({profile?.analyzed_repositories.length ?? 0} repos)
              </p>
            </div>

            <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                  Resume-Only Skills
                </span>
                <FileBadge className="h-4 w-4 text-amber-600" />
              </div>
              <p className="mt-3 text-3xl font-bold text-amber-700">
                {resumeOnlyCount}
              </p>
              <p className="mt-2 text-xs text-slate-500">
                Claimed in resume without AST repo evidence
              </p>
            </div>

            <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                  Critical Gaps &amp; Roadmap
                </span>
                <Compass className="h-4 w-4 text-rose-600" />
              </div>
              <p className="mt-3 text-3xl font-bold text-rose-700">
                {analysis?.critical_gaps.length ?? 0}
              </p>
              <div className="mt-2 flex items-center justify-between text-xs text-slate-500">
                <span>
                  {analysis?.roadmap.total_estimated_hours ?? 0} hrs estimated
                </span>
                <Link
                  href="/roadmap"
                  className="font-semibold text-indigo-600 hover:text-indigo-700"
                >
                  Open DAG →
                </Link>
              </div>
            </div>
          </div>

          {/* Radar Chart + Gap Breakdown */}
          <div className="grid gap-6 lg:grid-cols-12">
            <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm lg:col-span-7">
              <div className="mb-4 flex items-center justify-between">
                <div>
                  <h2 className="text-base font-semibold text-slate-900">
                    Student Verified Skills vs. Industry Demand
                  </h2>
                  <p className="text-xs text-slate-500">
                    Scaled 0–100 from merged AST/resume confidence vs. Pinecone role weights
                  </p>
                </div>
              </div>

              {radarData.length > 0 ? (
                <div className="h-[360px] w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <RadarChart cx="50%" cy="50%" outerRadius="72%" data={radarData}>
                      <PolarGrid stroke="#e2e8f0" />
                      <PolarAngleAxis
                        dataKey="skill"
                        tick={{ fill: "#334155", fontSize: 12 }}
                      />
                      <PolarRadiusAxis
                        angle={30}
                        domain={[0, 100]}
                        tick={{ fill: "#64748b", fontSize: 10 }}
                      />
                      <Radar
                        name="Student Verified"
                        dataKey="studentVerified"
                        stroke="#4f46e5"
                        fill="#4f46e5"
                        fillOpacity={0.35}
                      />
                      <Radar
                        name="Industry Demand"
                        dataKey="industryDemand"
                        stroke="#f43f5e"
                        fill="#f43f5e"
                        fillOpacity={0.2}
                      />
                      <Legend />
                      <Tooltip />
                    </RadarChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <p className="py-16 text-center text-sm text-slate-500">
                  No radar data points available for this profile yet.
                </p>
              )}
            </div>

            <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm lg:col-span-5">
              <div className="mb-4 flex items-center justify-between">
                <div>
                  <h2 className="text-base font-semibold text-slate-900">
                    Priority Skill Gaps
                  </h2>
                  <p className="text-xs text-slate-500">
                    Filtered by NumPy cosine similarity &amp; coverage thresholds
                  </p>
                </div>
                <Link
                  href="/roadmap"
                  className="text-xs font-semibold text-indigo-600 hover:underline"
                >
                  View DAG
                </Link>
              </div>

              <div className="space-y-3">
                {[
                  ...(analysis?.critical_gaps ?? []),
                  ...(analysis?.moderate_gaps ?? []),
                ]
                  .slice(0, 6)
                  .map((gap) => (
                    <div
                      key={gap.skill_id}
                      className="rounded-xl border border-slate-200 bg-slate-50/80 p-3.5"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-sm font-semibold text-slate-900">
                          {gap.skill_name}
                        </span>
                        <span
                          className={`rounded-full px-2.5 py-0.5 text-xs font-semibold ${
                            gap.priority === "critical"
                              ? "bg-rose-100 text-rose-700"
                              : "bg-amber-100 text-amber-700"
                          }`}
                        >
                          {gap.priority}
                        </span>
                      </div>
                      <div className="mt-2 grid grid-cols-3 gap-2 text-xs text-slate-600">
                        <span>
                          Cosine: {(gap.semantic_similarity * 100).toFixed(0)}%
                        </span>
                        <span>
                          Coverage: {(gap.effective_coverage * 100).toFixed(0)}%
                        </span>
                        <span>
                          Severity: {(gap.gap_severity * 100).toFixed(0)}%
                        </span>
                      </div>
                    </div>
                  ))}

                {analysis &&
                  analysis.matched_skills.length === 0 &&
                  analysis.critical_gaps.length === 0 &&
                  analysis.moderate_gaps.length === 0 ? (
                    <div className="rounded-xl border border-amber-200 bg-amber-50 p-4 text-xs text-amber-900">
                      No industry benchmarks are indexed in Pinecone yet for{" "}
                      <code className="rounded bg-amber-100 px-1 py-0.5 font-mono">
                        {analysis.target_role_id}
                      </code>
                      . Re-run on{" "}
                      <Link href="/upload" className="font-semibold underline">
                        /upload
                      </Link>{" "}
                      with a target job description checked to populate Pinecone role requirements.
                    </div>
                  ) : analysis &&
                  analysis.critical_gaps.length === 0 &&
                  analysis.moderate_gaps.length === 0 && (
                    <div className="flex items-center gap-2 rounded-xl border border-emerald-200 bg-emerald-50 p-4 text-sm text-emerald-800">
                      <ShieldCheck className="h-5 w-5 text-emerald-600" />
                      <span>
                        No critical or moderate skill gaps detected for this role.
                      </span>
                    </div>
                  )}
              </div>
            </div>
          </div>

          {/* AST Code-Verified vs. Resume-Only Table */}
          <div className="rounded-2xl border border-slate-200 bg-white shadow-sm">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 px-6 py-4">
              <div>
                <h2 className="text-base font-semibold text-slate-900">
                  AST Code-Verified vs. Resume-Only Skills
                </h2>
                <p className="text-xs text-slate-500">
                  Distinguishes skills proven in GitHub Python AST from unverified resume claims
                </p>
              </div>

              <div className="flex items-center gap-1.5 rounded-lg bg-slate-100 p-1 text-xs font-medium">
                {(
                  [
                    { key: "all", label: `All (${profile?.skills.length ?? 0})` },
                    {
                      key: "code_verified",
                      label: `AST Code-Verified (${codeVerifiedCount})`,
                    },
                    {
                      key: "resume_only",
                      label: `Resume-Only (${resumeOnlyCount})`,
                    },
                  ] as const
                ).map((tab) => (
                  <button
                    key={tab.key}
                    type="button"
                    onClick={() => setSkillFilter(tab.key)}
                    className={`rounded-md px-3 py-1.5 transition ${
                      skillFilter === tab.key
                        ? "bg-white text-slate-900 shadow-sm"
                        : "text-slate-600 hover:text-slate-900"
                    }`}
                  >
                    {tab.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left text-sm">
                <thead className="bg-slate-50 text-xs font-semibold uppercase tracking-wider text-slate-500">
                  <tr>
                    <th className="px-6 py-3">Skill</th>
                    <th className="px-6 py-3">Verification</th>
                    <th className="px-6 py-3">Resume Score</th>
                    <th className="px-6 py-3">AST Code Score</th>
                    <th className="px-6 py-3">Merged Confidence</th>
                    <th className="px-6 py-3">Evidence</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200">
                  {filteredSkills.map((skill) => {
                    const isCodeVerified =
                      skill.verification_status === "verified_by_code";
                    const isDiscovered =
                      skill.verification_status === "discovered_in_code";

                    return (
                      <tr key={skill.skill_id} className="hover:bg-slate-50/70">
                        <td className="px-6 py-4">
                          <div className="font-medium text-slate-900">
                            {skill.display_name}
                          </div>
                          <div className="text-xs text-slate-500">
                            {skill.category}
                          </div>
                        </td>
                        <td className="px-6 py-4">
                          <span
                            className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-semibold ${
                              isCodeVerified
                                ? "bg-emerald-100 text-emerald-800"
                                : isDiscovered
                                  ? "bg-sky-100 text-sky-800"
                                  : "bg-amber-100 text-amber-800"
                            }`}
                          >
                            {isCodeVerified
                              ? "AST Code-Verified"
                              : isDiscovered
                                ? "Discovered in Code"
                                : "Resume-Only"}
                          </span>
                        </td>
                        <td className="px-6 py-4 font-mono text-xs text-slate-700">
                          {Math.round(skill.resume_confidence * 100)}%
                        </td>
                        <td className="px-6 py-4 font-mono text-xs text-slate-700">
                          {Math.round(skill.ast_confidence * 100)}%
                        </td>
                        <td className="px-6 py-4 font-mono text-xs font-semibold text-slate-900">
                          {Math.round(skill.merged_confidence * 100)}%
                        </td>
                        <td className="max-w-md px-6 py-4 text-xs text-slate-600">
                          {skill.evidence.length > 0
                            ? skill.evidence.join(" • ")
                            : "No supporting snippet recorded"}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
