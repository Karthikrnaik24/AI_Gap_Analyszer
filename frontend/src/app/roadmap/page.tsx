"use client";

import { FormEvent, useEffect, useMemo, useState } from "react";
import Link from "next/link";
import {
  Background,
  Controls,
  Handle,
  MarkerType,
  MiniMap,
  Position,
  ReactFlow,
  type Edge,
  type Node,
  type NodeProps,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import {
  AlertCircle,
  ArrowRight,
  Clock,
  ExternalLink,
  GitBranch,
  Loader2,
  RefreshCw,
} from "lucide-react";
import {
  extractApiErrorMessage,
  generateRoadmap,
  type MentorGapAnalysisResult,
  type RoadmapStep,
} from "@/lib/api";
import { loadSession, saveSession } from "@/lib/session";

type SkillNodeData = {
  step: RoadmapStep;
  onSelect: (step: RoadmapStep) => void;
};

type SkillFlowNode = Node<SkillNodeData, "skillNode">;

function SkillDagNode({ data }: NodeProps<SkillFlowNode>) {
  const { step, onSelect } = data;

  const badgeStyle =
    step.priority === "critical"
      ? "bg-rose-100 text-rose-700"
      : step.priority === "moderate"
        ? "bg-amber-100 text-amber-700"
        : "bg-slate-100 text-slate-700";

  return (
    <div
      onClick={() => onSelect(step)}
      className={`w-64 cursor-pointer rounded-xl border bg-white p-3.5 shadow-sm transition hover:shadow-md ${
        step.is_critical_path
          ? "border-indigo-500 ring-2 ring-indigo-500/20"
          : "border-slate-200"
      }`}
    >
      <Handle
        type="target"
        position={Position.Left}
        className="!h-2.5 !w-2.5 !bg-indigo-500"
      />

      <div className="flex items-start justify-between gap-2">
        <div>
          <span className="text-[11px] font-semibold uppercase tracking-wider text-indigo-600">
            Step {step.order} · Phase {step.phase}
          </span>
          <h3 className="mt-0.5 text-sm font-semibold text-slate-900">
            {step.display_name}
          </h3>
        </div>
        <span
          className={`shrink-0 rounded-full px-2 py-0.5 text-[10px] font-semibold uppercase ${badgeStyle}`}
        >
          {step.priority}
        </span>
      </div>

      <div className="mt-2 flex items-center gap-3 text-xs text-slate-500">
        <span className="inline-flex items-center gap-1">
          <Clock className="h-3.5 w-3.5" />
          {step.estimated_hours}h
        </span>
        <span className="capitalize">{step.category.replace("_", " ")}</span>
      </div>

      {step.resources.length > 0 && (
        <div className="mt-2.5 space-y-1 border-t border-slate-100 pt-2">
          {step.resources.slice(0, 2).map((res) => (
            <a
              key={res.url}
              href={res.url}
              target="_blank"
              rel="noopener noreferrer"
              onClick={(e) => e.stopPropagation()}
              className="flex items-center justify-between gap-1.5 rounded-md bg-slate-50 px-2 py-1 text-xs font-medium text-indigo-700 hover:bg-indigo-50"
            >
              <span className="truncate">{res.title}</span>
              <ExternalLink className="h-3 w-3 shrink-0" />
            </a>
          ))}
        </div>
      )}

      <Handle
        type="source"
        position={Position.Right}
        className="!h-2.5 !w-2.5 !bg-indigo-500"
      />
    </div>
  );
}

const nodeTypes = { skillNode: SkillDagNode };

export default function RoadmapPage() {
  const [studentIdInput, setStudentIdInput] = useState("");
  const [targetRoleInput, setTargetRoleInput] = useState("");
  const [analysis, setAnalysis] = useState<MentorGapAnalysisResult | null>(null);
  const [selectedStep, setSelectedStep] = useState<RoadmapStep | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const session = loadSession();
    if (session.studentId) setStudentIdInput(session.studentId);
    if (session.targetRoleId) setTargetRoleInput(session.targetRoleId);
    if (session.analysis) {
      setAnalysis(session.analysis);
      setSelectedStep(session.analysis.roadmap.ordered_steps[0] ?? null);
    }
  }, []);

  async function handleGenerateRoadmap(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError(null);
    if (!studentIdInput.trim() || !targetRoleInput.trim()) {
      setError("Enter both Student ID and Target Role ID.");
      return;
    }

    setLoading(true);
    try {
      const result = await generateRoadmap({
        student_id: studentIdInput.trim(),
        target_role_id: targetRoleInput.trim(),
      });
      setAnalysis(result);
      setSelectedStep(result.roadmap.ordered_steps[0] ?? null);
      const current = loadSession();
      saveSession({
        ...current,
        studentId: studentIdInput.trim(),
        targetRoleId: targetRoleInput.trim(),
        analysis: result,
      });
    } catch (err) {
      setError(extractApiErrorMessage(err));
    } finally {
      setLoading(false);
    }
  }

  const { nodes, edges } = useMemo(() => {
    const steps = analysis?.roadmap.ordered_steps ?? [];
    const roadmapEdges = analysis?.roadmap.edges ?? [];
    const criticalSet = new Set(analysis?.roadmap.critical_path ?? []);

    const phaseRowCounters = new Map<number, number>();
    const flowNodes: SkillFlowNode[] = steps.map((step) => {
      const rowIndex = phaseRowCounters.get(step.phase) ?? 0;
      phaseRowCounters.set(step.phase, rowIndex + 1);

      return {
        id: step.skill_id,
        type: "skillNode",
        position: {
          x: (step.phase - 1) * 330 + 40,
          y: rowIndex * 210 + 40,
        },
        data: {
          step,
          onSelect: (clicked) => setSelectedStep(clicked),
        },
      };
    });

    const flowEdges: Edge[] = roadmapEdges.map((edge) => {
      const onCriticalPath =
        criticalSet.has(edge.source) && criticalSet.has(edge.target);
      return {
        id: `${edge.source}->${edge.target}`,
        source: edge.source,
        target: edge.target,
        animated: onCriticalPath,
        style: {
          stroke: onCriticalPath ? "#4f46e5" : "#94a3b8",
          strokeWidth: onCriticalPath ? 2.5 : 1.5,
        },
        markerEnd: {
          type: MarkerType.ArrowClosed,
          color: onCriticalPath ? "#4f46e5" : "#94a3b8",
        },
      };
    });

    return { nodes: flowNodes, edges: flowEdges };
  }, [analysis]);

  return (
    <div className="space-y-6">
      <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            Interactive DAG Learning Roadmap
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            Topologically sorted prerequisite modules powered by NetworkX and
            verified official documentation links.
          </p>
        </div>

        <form
          onSubmit={handleGenerateRoadmap}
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
            className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-3.5 py-2 text-sm font-semibold text-white transition hover:bg-indigo-700 disabled:opacity-60"
          >
            {loading ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <RefreshCw className="h-4 w-4" />
            )}
            <span>Generate Roadmap</span>
          </button>
        </form>
      </div>

      {error && (
        <div className="flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
          <span>{error}</span>
        </div>
      )}

      {!analysis || analysis.roadmap.ordered_steps.length === 0 ? (
        <div className="rounded-2xl border border-dashed border-slate-300 bg-white p-12 text-center shadow-sm">
          <GitBranch className="mx-auto mb-3 h-10 w-10 text-indigo-600" />
          <h2 className="text-lg font-semibold text-slate-900">
            No DAG Roadmap Loaded
          </h2>
          <p className="mx-auto mt-2 max-w-md text-sm text-slate-600">
            Run a student analysis on the Upload page or enter a Student ID &amp;
            Target Role ID above to generate a topologically sorted roadmap.
          </p>
          <div className="mt-6 flex justify-center">
            <Link
              href="/upload"
              className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white shadow-sm hover:bg-indigo-700"
            >
              <span>Upload Profile</span>
              <ArrowRight className="h-4 w-4" />
            </Link>
          </div>
        </div>
      ) : (
        <div className="grid gap-6 lg:grid-cols-12">
          <div className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm lg:col-span-8">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 px-5 py-3 text-xs text-slate-600">
              <span>
                <strong>{analysis.roadmap.ordered_steps.length}</strong> modules ·{" "}
                <strong>{analysis.roadmap.total_estimated_hours}</strong> total hours ·{" "}
                DAG acyclic: <strong>{analysis.roadmap.is_acyclic ? "Yes" : "No"}</strong>
              </span>
              <span>Click any node to inspect prerequisites &amp; links</span>
            </div>

            <div className="h-[640px] w-full">
              <ReactFlow
                nodes={nodes}
                edges={edges}
                nodeTypes={nodeTypes}
                fitView
                fitViewOptions={{ padding: 0.2 }}
              >
                <Background gap={16} color="#e2e8f0" />
                <Controls />
                <MiniMap
                  nodeColor={(n) =>
                    (n.data as SkillNodeData)?.step?.is_critical_path
                      ? "#4f46e5"
                      : "#cbd5e1"
                  }
                />
              </ReactFlow>
            </div>
          </div>

          <aside className="space-y-4 rounded-2xl border border-slate-200 bg-white p-5 shadow-sm lg:col-span-4">
            <h2 className="text-base font-semibold text-slate-900">
              {selectedStep ? selectedStep.display_name : "Module Details"}
            </h2>

            {selectedStep ? (
              <div className="space-y-4 text-sm">
                <div className="flex flex-wrap gap-2 text-xs">
                  <span className="rounded-full bg-indigo-50 px-2.5 py-1 font-semibold text-indigo-700">
                    Order #{selectedStep.order}
                  </span>
                  <span className="rounded-full bg-slate-100 px-2.5 py-1 font-medium text-slate-700">
                    Phase {selectedStep.phase}
                  </span>
                  <span className="rounded-full bg-slate-100 px-2.5 py-1 font-medium text-slate-700">
                    {selectedStep.estimated_hours} hrs
                  </span>
                </div>

                <div>
                  <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                    Pending Prerequisites
                  </p>
                  {selectedStep.prerequisites.length > 0 ? (
                    <div className="mt-1.5 flex flex-wrap gap-1.5">
                      {selectedStep.prerequisites.map((p) => (
                        <span
                          key={p}
                          className="rounded-md bg-amber-50 px-2 py-1 text-xs font-medium text-amber-800"
                        >
                          {p}
                        </span>
                      ))}
                    </div>
                  ) : (
                    <p className="mt-1 text-xs text-slate-500">
                      Ready to start immediately (no unmastered prerequisites).
                    </p>
                  )}
                </div>

                {selectedStep.completed_prerequisites.length > 0 && (
                  <div>
                    <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                      Already Mastered Prerequisites
                    </p>
                    <div className="mt-1.5 flex flex-wrap gap-1.5">
                      {selectedStep.completed_prerequisites.map((p) => (
                        <span
                          key={p}
                          className="rounded-md bg-emerald-50 px-2 py-1 text-xs font-medium text-emerald-800"
                        >
                          {p}
                        </span>
                      ))}
                    </div>
                  </div>
                )}

                <div>
                  <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                    Verified Learning Resources
                  </p>
                  {selectedStep.resources.length > 0 ? (
                    <ul className="mt-2 space-y-2">
                      {selectedStep.resources.map((resource) => (
                        <li key={resource.url}>
                          <a
                            href={resource.url}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="flex items-center justify-between gap-2 rounded-xl border border-slate-200 p-3 transition hover:border-indigo-300 hover:bg-indigo-50/40"
                          >
                            <div>
                              <p className="text-xs font-semibold text-indigo-700">
                                {resource.title}
                              </p>
                              <p className="text-[11px] text-slate-500">
                                {resource.provider} · {resource.resource_type}
                              </p>
                            </div>
                            <ExternalLink className="h-4 w-4 shrink-0 text-indigo-600" />
                          </a>
                        </li>
                      ))}
                    </ul>
                  ) : (
                    <p className="mt-1 text-xs text-slate-500">
                      No static catalog link attached for this custom skill.
                    </p>
                  )}
                </div>
              </div>
            ) : null}

            <div className="border-t border-slate-200 pt-4">
              <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                Topological Sequence
              </p>
              <ol className="mt-2 max-h-56 space-y-1.5 overflow-y-auto pr-1 text-xs">
                {analysis.roadmap.ordered_steps.map((step) => (
                  <li key={step.skill_id}>
                    <button
                      type="button"
                      onClick={() => setSelectedStep(step)}
                      className={`flex w-full items-center justify-between rounded-lg px-2.5 py-1.5 text-left transition ${
                        selectedStep?.skill_id === step.skill_id
                          ? "bg-indigo-50 font-semibold text-indigo-700"
                          : "text-slate-700 hover:bg-slate-100"
                      }`}
                    >
                      <span>
                        {step.order}. {step.display_name}
                      </span>
                      <span className="text-[11px] text-slate-400">
                        P{step.phase}
                      </span>
                    </button>
                  </li>
                ))}
              </ol>
            </div>
          </aside>
        </div>
      )}
    </div>
  );
}
