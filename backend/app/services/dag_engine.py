"""Directed Acyclic Graph (DAG) learning roadmap engine powered by NetworkX."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import networkx as nx
from pydantic import BaseModel, Field


class VerifiedResource(BaseModel):
    """Verified learning resource or official documentation link for a skill."""

    title: str
    url: str
    provider: str
    resource_type: str = "documentation"


class RoadmapStep(BaseModel):
    """A single topologically ordered skill node in a student's learning roadmap."""

    order: int
    phase: int
    skill_id: str
    display_name: str
    category: str
    estimated_hours: int
    prerequisites: list[str] = Field(default_factory=list)
    completed_prerequisites: list[str] = Field(default_factory=list)
    is_critical_path: bool = False
    priority: str = "recommended"
    resources: list[VerifiedResource] = Field(default_factory=list)


class RoadmapEdge(BaseModel):
    """Directed prerequisite edge (`source` must be learned before `target`)."""

    source: str
    target: str


class LearningRoadmap(BaseModel):
    """Topologically sorted DAG learning roadmap with phases and verified links."""

    is_acyclic: bool
    target_skills: list[str] = Field(default_factory=list)
    ordered_steps: list[RoadmapStep] = Field(default_factory=list)
    phases: dict[int, list[str]] = Field(default_factory=dict)
    edges: list[RoadmapEdge] = Field(default_factory=list)
    critical_path: list[str] = Field(default_factory=list)
    total_estimated_hours: int = 0


@dataclass(frozen=True)
class SkillCatalogEntry:
    """Canonical skill metadata, prerequisite edges, and verified resource links."""

    skill_id: str
    display_name: str
    category: str
    estimated_hours: int
    prerequisites: tuple[str, ...]
    resources: tuple[VerifiedResource, ...]


SKILL_CATALOG: dict[str, SkillCatalogEntry] = {
    "git": SkillCatalogEntry(
        skill_id="git",
        display_name="Git & Version Control",
        category="devops",
        estimated_hours=6,
        prerequisites=(),
        resources=(
            VerifiedResource(
                title="Git Official Documentation",
                url="https://git-scm.com/doc",
                provider="Git",
                resource_type="documentation",
            ),
            VerifiedResource(
                title="Pro Git Book",
                url="https://git-scm.com/book/en/v2",
                provider="Git",
                resource_type="book",
            ),
        ),
    ),
    "python": SkillCatalogEntry(
        skill_id="python",
        display_name="Python",
        category="programming",
        estimated_hours=20,
        prerequisites=(),
        resources=(
            VerifiedResource(
                title="The Python Tutorial",
                url="https://docs.python.org/3/tutorial/index.html",
                provider="Python Software Foundation",
                resource_type="documentation",
            ),
            VerifiedResource(
                title="Python 3 Standard Library Reference",
                url="https://docs.python.org/3/library/index.html",
                provider="Python Software Foundation",
                resource_type="documentation",
            ),
        ),
    ),
    "data_structures_algorithms": SkillCatalogEntry(
        skill_id="data_structures_algorithms",
        display_name="Data Structures & Algorithms",
        category="cs_fundamentals",
        estimated_hours=30,
        prerequisites=("python",),
        resources=(
            VerifiedResource(
                title="Python Data Structures Documentation",
                url="https://docs.python.org/3/tutorial/datastructures.html",
                provider="Python Software Foundation",
                resource_type="documentation",
            ),
            VerifiedResource(
                title="MIT 6.006 Introduction to Algorithms",
                url="https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-spring-2020/",
                provider="MIT OpenCourseWare",
                resource_type="course",
            ),
        ),
    ),
    "async_python": SkillCatalogEntry(
        skill_id="async_python",
        display_name="Async Python (asyncio)",
        category="programming",
        estimated_hours=12,
        prerequisites=("python",),
        resources=(
            VerifiedResource(
                title="Python asyncio Documentation",
                url="https://docs.python.org/3/library/asyncio.html",
                provider="Python Software Foundation",
                resource_type="documentation",
            ),
        ),
    ),
    "pytest": SkillCatalogEntry(
        skill_id="pytest",
        display_name="Pytest & Automated Testing",
        category="testing",
        estimated_hours=10,
        prerequisites=("python",),
        resources=(
            VerifiedResource(
                title="pytest Documentation",
                url="https://docs.pytest.org/en/stable/",
                provider="pytest",
                resource_type="documentation",
            ),
        ),
    ),
    "rest_apis": SkillCatalogEntry(
        skill_id="rest_apis",
        display_name="RESTful API Design & HTTP",
        category="backend",
        estimated_hours=10,
        prerequisites=("python",),
        resources=(
            VerifiedResource(
                title="MDN HTTP Overview",
                url="https://developer.mozilla.org/en-US/docs/Web/HTTP/Guides/Overview",
                provider="MDN Web Docs",
                resource_type="documentation",
            ),
        ),
    ),
    "fastapi": SkillCatalogEntry(
        skill_id="fastapi",
        display_name="FastAPI",
        category="backend",
        estimated_hours=16,
        prerequisites=("python", "async_python", "rest_apis"),
        resources=(
            VerifiedResource(
                title="FastAPI Official Documentation",
                url="https://fastapi.tiangolo.com/",
                provider="Tiangolo / FastAPI",
                resource_type="documentation",
            ),
            VerifiedResource(
                title="Pydantic V2 Documentation",
                url="https://docs.pydantic.dev/latest/",
                provider="Pydantic",
                resource_type="documentation",
            ),
        ),
    ),
    "sql": SkillCatalogEntry(
        skill_id="sql",
        display_name="SQL & Relational Modeling",
        category="database",
        estimated_hours=16,
        prerequisites=(),
        resources=(
            VerifiedResource(
                title="PostgreSQL SQL Tutorial",
                url="https://www.postgresql.org/docs/current/tutorial.html",
                provider="PostgreSQL Global Development Group",
                resource_type="documentation",
            ),
        ),
    ),
    "postgresql": SkillCatalogEntry(
        skill_id="postgresql",
        display_name="PostgreSQL",
        category="database",
        estimated_hours=14,
        prerequisites=("sql",),
        resources=(
            VerifiedResource(
                title="PostgreSQL Official Documentation",
                url="https://www.postgresql.org/docs/current/",
                provider="PostgreSQL Global Development Group",
                resource_type="documentation",
            ),
        ),
    ),
    "sqlalchemy": SkillCatalogEntry(
        skill_id="sqlalchemy",
        display_name="SQLAlchemy",
        category="database",
        estimated_hours=14,
        prerequisites=("python", "sql"),
        resources=(
            VerifiedResource(
                title="SQLAlchemy 2.0 Documentation",
                url="https://docs.sqlalchemy.org/en/20/",
                provider="SQLAlchemy",
                resource_type="documentation",
            ),
        ),
    ),
    "mongodb": SkillCatalogEntry(
        skill_id="mongodb",
        display_name="MongoDB",
        category="database",
        estimated_hours=12,
        prerequisites=(),
        resources=(
            VerifiedResource(
                title="MongoDB Manual",
                url="https://www.mongodb.com/docs/manual/",
                provider="MongoDB",
                resource_type="documentation",
            ),
        ),
    ),
    "motor": SkillCatalogEntry(
        skill_id="motor",
        display_name="Motor (Async MongoDB Driver)",
        category="database",
        estimated_hours=8,
        prerequisites=("async_python", "mongodb"),
        resources=(
            VerifiedResource(
                title="Motor Documentation",
                url="https://motor.readthedocs.io/en/stable/",
                provider="MongoDB / Read the Docs",
                resource_type="documentation",
            ),
        ),
    ),
    "redis": SkillCatalogEntry(
        skill_id="redis",
        display_name="Redis Caching & Queues",
        category="database",
        estimated_hours=10,
        prerequisites=("rest_apis",),
        resources=(
            VerifiedResource(
                title="Redis Documentation",
                url="https://redis.io/docs/latest/",
                provider="Redis",
                resource_type="documentation",
            ),
        ),
    ),
    "numpy": SkillCatalogEntry(
        skill_id="numpy",
        display_name="NumPy",
        category="ai_ml",
        estimated_hours=12,
        prerequisites=("python",),
        resources=(
            VerifiedResource(
                title="NumPy User Guide",
                url="https://numpy.org/doc/stable/user/index.html",
                provider="NumPy",
                resource_type="documentation",
            ),
        ),
    ),
    "pandas": SkillCatalogEntry(
        skill_id="pandas",
        display_name="Pandas",
        category="ai_ml",
        estimated_hours=14,
        prerequisites=("python", "numpy"),
        resources=(
            VerifiedResource(
                title="Pandas User Guide",
                url="https://pandas.pydata.org/docs/user_guide/index.html",
                provider="Pandas",
                resource_type="documentation",
            ),
        ),
    ),
    "scikit_learn": SkillCatalogEntry(
        skill_id="scikit_learn",
        display_name="scikit-learn",
        category="ai_ml",
        estimated_hours=18,
        prerequisites=("numpy", "pandas"),
        resources=(
            VerifiedResource(
                title="scikit-learn User Guide",
                url="https://scikit-learn.org/stable/user_guide.html",
                provider="scikit-learn",
                resource_type="documentation",
            ),
        ),
    ),
    "pytorch": SkillCatalogEntry(
        skill_id="pytorch",
        display_name="PyTorch",
        category="ai_ml",
        estimated_hours=24,
        prerequisites=("python", "numpy"),
        resources=(
            VerifiedResource(
                title="PyTorch Tutorials",
                url="https://pytorch.org/tutorials/",
                provider="PyTorch",
                resource_type="tutorial",
            ),
            VerifiedResource(
                title="PyTorch Documentation",
                url="https://pytorch.org/docs/stable/index.html",
                provider="PyTorch",
                resource_type="documentation",
            ),
        ),
    ),
    "vector_databases": SkillCatalogEntry(
        skill_id="vector_databases",
        display_name="Vector Databases & Embeddings",
        category="ai_ml",
        estimated_hours=10,
        prerequisites=("python", "numpy"),
        resources=(
            VerifiedResource(
                title="Pinecone Vector Database Overview",
                url="https://docs.pinecone.io/guides/get-started/overview",
                provider="Pinecone",
                resource_type="documentation",
            ),
        ),
    ),
    "pinecone": SkillCatalogEntry(
        skill_id="pinecone",
        display_name="Pinecone",
        category="ai_ml",
        estimated_hours=8,
        prerequisites=("vector_databases",),
        resources=(
            VerifiedResource(
                title="Pinecone Python SDK & Quickstart",
                url="https://docs.pinecone.io/guides/get-started/quickstart",
                provider="Pinecone",
                resource_type="documentation",
            ),
        ),
    ),
    "gemini_api": SkillCatalogEntry(
        skill_id="gemini_api",
        display_name="Google Gemini API",
        category="ai_ml",
        estimated_hours=10,
        prerequisites=("python", "rest_apis"),
        resources=(
            VerifiedResource(
                title="Gemini API Documentation",
                url="https://ai.google.dev/gemini-api/docs",
                provider="Google AI for Developers",
                resource_type="documentation",
            ),
            VerifiedResource(
                title="Gemini Embeddings Guide",
                url="https://ai.google.dev/gemini-api/docs/embeddings",
                provider="Google AI for Developers",
                resource_type="documentation",
            ),
        ),
    ),
    "llm_engineering": SkillCatalogEntry(
        skill_id="llm_engineering",
        display_name="LLM Engineering & RAG Systems",
        category="ai_ml",
        estimated_hours=20,
        prerequisites=("gemini_api", "vector_databases", "fastapi"),
        resources=(
            VerifiedResource(
                title="Gemini API Structured Outputs Guide",
                url="https://ai.google.dev/gemini-api/docs/structured-output",
                provider="Google AI for Developers",
                resource_type="documentation",
            ),
        ),
    ),
    "networkx": SkillCatalogEntry(
        skill_id="networkx",
        display_name="NetworkX Graph Algorithms",
        category="ai_ml",
        estimated_hours=8,
        prerequisites=("python", "data_structures_algorithms"),
        resources=(
            VerifiedResource(
                title="NetworkX Official Documentation",
                url="https://networkx.org/documentation/stable/",
                provider="NetworkX",
                resource_type="documentation",
            ),
        ),
    ),
    "javascript": SkillCatalogEntry(
        skill_id="javascript",
        display_name="JavaScript (ES6+)",
        category="frontend",
        estimated_hours=20,
        prerequisites=(),
        resources=(
            VerifiedResource(
                title="MDN JavaScript Guide",
                url="https://developer.mozilla.org/en-US/docs/Web/JavaScript/Guide",
                provider="MDN Web Docs",
                resource_type="documentation",
            ),
        ),
    ),
    "typescript": SkillCatalogEntry(
        skill_id="typescript",
        display_name="TypeScript",
        category="frontend",
        estimated_hours=14,
        prerequisites=("javascript",),
        resources=(
            VerifiedResource(
                title="TypeScript Handbook",
                url="https://www.typescriptlang.org/docs/handbook/intro.html",
                provider="Microsoft TypeScript",
                resource_type="documentation",
            ),
        ),
    ),
    "react": SkillCatalogEntry(
        skill_id="react",
        display_name="React",
        category="frontend",
        estimated_hours=20,
        prerequisites=("javascript", "typescript"),
        resources=(
            VerifiedResource(
                title="React Official Learn Guide",
                url="https://react.dev/learn",
                provider="Meta / React",
                resource_type="documentation",
            ),
        ),
    ),
    "nextjs": SkillCatalogEntry(
        skill_id="nextjs",
        display_name="Next.js (App Router)",
        category="frontend",
        estimated_hours=18,
        prerequisites=("react", "typescript"),
        resources=(
            VerifiedResource(
                title="Next.js App Router Documentation",
                url="https://nextjs.org/docs/app",
                provider="Vercel / Next.js",
                resource_type="documentation",
            ),
        ),
    ),
    "tailwindcss": SkillCatalogEntry(
        skill_id="tailwindcss",
        display_name="Tailwind CSS",
        category="frontend",
        estimated_hours=8,
        prerequisites=(),
        resources=(
            VerifiedResource(
                title="Tailwind CSS Documentation",
                url="https://tailwindcss.com/docs/installation",
                provider="Tailwind Labs",
                resource_type="documentation",
            ),
        ),
    ),
    "docker": SkillCatalogEntry(
        skill_id="docker",
        display_name="Docker & Containerization",
        category="devops",
        estimated_hours=12,
        prerequisites=("git",),
        resources=(
            VerifiedResource(
                title="Docker Official Documentation",
                url="https://docs.docker.com/get-started/",
                provider="Docker",
                resource_type="documentation",
            ),
        ),
    ),
    "ci_cd": SkillCatalogEntry(
        skill_id="ci_cd",
        display_name="CI/CD Pipelines (GitHub Actions)",
        category="devops",
        estimated_hours=10,
        prerequisites=("git", "pytest", "docker"),
        resources=(
            VerifiedResource(
                title="GitHub Actions Documentation",
                url="https://docs.github.com/en/actions",
                provider="GitHub",
                resource_type="documentation",
            ),
        ),
    ),
    "kubernetes": SkillCatalogEntry(
        skill_id="kubernetes",
        display_name="Kubernetes",
        category="devops",
        estimated_hours=22,
        prerequisites=("docker",),
        resources=(
            VerifiedResource(
                title="Kubernetes Official Documentation",
                url="https://kubernetes.io/docs/home/",
                provider="CNCF / Kubernetes",
                resource_type="documentation",
            ),
        ),
    ),
    "system_design": SkillCatalogEntry(
        skill_id="system_design",
        display_name="Distributed System Design",
        category="backend",
        estimated_hours=24,
        prerequisites=("fastapi", "postgresql", "redis", "docker"),
        resources=(
            VerifiedResource(
                title="Google SRE Book",
                url="https://sre.google/sre-book/table-of-contents/",
                provider="Google",
                resource_type="book",
            ),
        ),
    ),
}

SKILL_ALIASES: dict[str, str] = {
    "python 3": "python",
    "python3": "python",
    "asyncio": "async_python",
    "async python": "async_python",
    "fast api": "fastapi",
    "pydantic": "fastapi",
    "motor mongodb async": "motor",
    "motor (mongodb async)": "motor",
    "pymongo": "mongodb",
    "mongo": "mongodb",
    "postgres": "postgresql",
    "asyncpg": "postgresql",
    "asyncpg (postgresql)": "postgresql",
    "psycopg": "postgresql",
    "psycopg2": "postgresql",
    "sql alchemy": "sqlalchemy",
    "sqlite3": "sql",
    "sqlite": "sql",
    "vector db": "vector_databases",
    "vector database": "vector_databases",
    "embeddings": "vector_databases",
    "rag": "llm_engineering",
    "llm": "llm_engineering",
    "llms": "llm_engineering",
    "gemini": "gemini_api",
    "google gemini": "gemini_api",
    "google genai": "gemini_api",
    "next.js": "nextjs",
    "next js": "nextjs",
    "tailwind": "tailwindcss",
    "tailwind css": "tailwindcss",
    "ts": "typescript",
    "js": "javascript",
    "k8s": "kubernetes",
    "github actions": "ci_cd",
    "cicd": "ci_cd",
    "ci/cd": "ci_cd",
    "dsa": "data_structures_algorithms",
    "algorithms": "data_structures_algorithms",
    "data structures": "data_structures_algorithms",
    "scikit-learn": "scikit_learn",
    "sklearn": "scikit_learn",
    "rest": "rest_apis",
    "rest api": "rest_apis",
    "rest apis": "rest_apis",
    "unit testing": "pytest",
    "testing": "pytest",
}


def normalize_skill_id(skill_name: str) -> str:
    """Normalize a skill display name or alias into a canonical snake_case identifier."""
    cleaned = skill_name.strip().lower()
    if cleaned in SKILL_ALIASES:
        return SKILL_ALIASES[cleaned]
    if cleaned in SKILL_CATALOG:
        return cleaned

    slug = re.sub(r"[^a-z0-9]+", "_", cleaned).strip("_")
    if slug in SKILL_ALIASES:
        return SKILL_ALIASES[slug]
    if slug in SKILL_CATALOG:
        return slug
    return slug or cleaned


class SkillDAGEngine:
    """Constructs and topologically orders skill prerequisite graphs using `networkx.DiGraph`."""

    def __init__(
        self,
        catalog: Mapping[str, SkillCatalogEntry] | None = None,
        custom_dependencies: Mapping[str, Sequence[str]] | None = None,
    ) -> None:
        self.catalog: dict[str, SkillCatalogEntry] = dict(catalog or SKILL_CATALOG)
        self.graph: nx.DiGraph = nx.DiGraph()
        self._build_base_graph()
        if custom_dependencies:
            self.add_dependencies(custom_dependencies)

    def _build_base_graph(self) -> None:
        for entry in self.catalog.values():
            self.graph.add_node(
                entry.skill_id,
                display_name=entry.display_name,
                category=entry.category,
                estimated_hours=entry.estimated_hours,
                resources=list(entry.resources),
            )

        for entry in self.catalog.values():
            for prereq in entry.prerequisites:
                prereq_id = normalize_skill_id(prereq)
                if prereq_id not in self.graph:
                    self._ensure_dynamic_node(prereq_id, display_name=prereq)
                self.graph.add_edge(prereq_id, entry.skill_id)

        if not nx.is_directed_acyclic_graph(self.graph):
            cycle = nx.find_cycle(self.graph)
            raise ValueError(f"Skill catalog graph contains a prerequisite cycle: {cycle}")

    def _ensure_dynamic_node(
        self,
        skill_id: str,
        *,
        display_name: str | None = None,
        category: str = "general",
        estimated_hours: int = 10,
        resources: Sequence[VerifiedResource] | None = None,
    ) -> None:
        if skill_id in self.graph:
            return
        entry = self.catalog.get(skill_id)
        if entry is not None:
            self.graph.add_node(
                entry.skill_id,
                display_name=entry.display_name,
                category=entry.category,
                estimated_hours=entry.estimated_hours,
                resources=list(entry.resources),
            )
            return

        pretty_name = display_name or skill_id.replace("_", " ").title()
        self.graph.add_node(
            skill_id,
            display_name=pretty_name,
            category=category,
            estimated_hours=estimated_hours,
            resources=list(resources or ()),
        )

    def add_dependencies(self, dependencies: Mapping[str, Sequence[str]]) -> None:
        """Add custom `(prerequisite -> skill)` edges while enforcing DAG acyclicity."""
        candidate = self.graph.copy()
        for skill, prereqs in dependencies.items():
            skill_id = normalize_skill_id(skill)
            if skill_id not in candidate:
                entry = self.catalog.get(skill_id)
                candidate.add_node(
                    skill_id,
                    display_name=entry.display_name if entry else skill,
                    category=entry.category if entry else "general",
                    estimated_hours=entry.estimated_hours if entry else 10,
                    resources=list(entry.resources) if entry else [],
                )
            for prereq in prereqs:
                prereq_id = normalize_skill_id(prereq)
                if prereq_id not in candidate:
                    p_entry = self.catalog.get(prereq_id)
                    candidate.add_node(
                        prereq_id,
                        display_name=p_entry.display_name if p_entry else prereq,
                        category=p_entry.category if p_entry else "general",
                        estimated_hours=p_entry.estimated_hours if p_entry else 10,
                        resources=list(p_entry.resources) if p_entry else [],
                    )
                if prereq_id == skill_id:
                    raise ValueError(f"Self-dependency is not allowed in a DAG: '{skill_id}'.")
                candidate.add_edge(prereq_id, skill_id)

        if not nx.is_directed_acyclic_graph(candidate):
            cycle = nx.find_cycle(candidate)
            raise ValueError(f"Adding dependencies introduced a cycle: {cycle}")
        self.graph = candidate

    def build_learning_roadmap(
        self,
        missing_skills: Iterable[str],
        *,
        known_skills: Iterable[str] | None = None,
        skill_priorities: Mapping[str, str] | None = None,
        custom_dependencies: Mapping[str, Sequence[str]] | None = None,
    ) -> LearningRoadmap:
        """Generate a topologically ordered learning roadmap for missing skills.

        Resolves all transitive prerequisites via `nx.ancestors`, excludes skills
        already mastered in `known_skills`, orders remaining skills via
        `nx.lexicographical_topological_sort` and `nx.topological_generations`,
        and attaches verified learning resource links to each step.
        """
        working_engine = self
        if custom_dependencies:
            working_engine = SkillDAGEngine(catalog=self.catalog)
            working_engine.graph = self.graph.copy()
            working_engine.add_dependencies(custom_dependencies)

        known_set = {normalize_skill_id(s) for s in (known_skills or ())}
        normalized_priorities = {
            normalize_skill_id(k): v for k, v in (skill_priorities or {}).items()
        }

        target_ids: list[str] = []
        for raw_skill in missing_skills:
            sid = normalize_skill_id(raw_skill)
            if not sid:
                continue
            working_engine._ensure_dynamic_node(sid, display_name=raw_skill)
            if sid not in known_set and sid not in target_ids:
                target_ids.append(sid)

        if not target_ids:
            return LearningRoadmap(is_acyclic=True)

        # Include all unmastered transitive prerequisites for every target skill.
        required_nodes: set[str] = set()
        for sid in target_ids:
            required_nodes.add(sid)
            for ancestor in nx.ancestors(working_engine.graph, sid):
                if ancestor not in known_set:
                    required_nodes.add(ancestor)

        subgraph: nx.DiGraph = working_engine.graph.subgraph(required_nodes).copy()
        is_acyclic = nx.is_directed_acyclic_graph(subgraph)
        if not is_acyclic:
            raise ValueError("Subgraph is not a valid DAG.")

        # Assign phase numbers from topological generations (wave 1 = foundations).
        phase_by_node: dict[str, int] = {}
        phases: dict[int, list[str]] = {}
        for phase_idx, generation in enumerate(nx.topological_generations(subgraph), start=1):
            sorted_gen = sorted(generation)
            phases[phase_idx] = sorted_gen
            for node_id in sorted_gen:
                phase_by_node[node_id] = phase_idx

        # Compute critical path weighted by estimated_hours.
        weighted_graph = subgraph.copy()
        for u, v in weighted_graph.edges():
            weighted_graph[u][v]["weight"] = int(
                weighted_graph.nodes[v].get("estimated_hours", 10)
            )
        critical_path = list(nx.dag_longest_path(weighted_graph, weight="weight"))
        critical_set = set(critical_path)

        ordered_ids = list(nx.lexicographical_topological_sort(subgraph))
        steps: list[RoadmapStep] = []
        total_hours = 0

        for order_idx, node_id in enumerate(ordered_ids, start=1):
            attrs = subgraph.nodes[node_id]
            est_hours = int(attrs.get("estimated_hours", 10))
            total_hours += est_hours

            all_prereqs = sorted(working_engine.graph.predecessors(node_id))
            pending_prereqs = [p for p in all_prereqs if p in required_nodes]
            completed_prereqs = [p for p in all_prereqs if p in known_set]

            priority = normalized_priorities.get(
                node_id,
                "critical" if node_id in critical_set or node_id in target_ids else "prerequisite",
            )

            steps.append(
                RoadmapStep(
                    order=order_idx,
                    phase=phase_by_node[node_id],
                    skill_id=node_id,
                    display_name=str(attrs.get("display_name", node_id)),
                    category=str(attrs.get("category", "general")),
                    estimated_hours=est_hours,
                    prerequisites=pending_prereqs,
                    completed_prerequisites=completed_prereqs,
                    is_critical_path=node_id in critical_set,
                    priority=priority,
                    resources=list(attrs.get("resources", [])),
                )
            )

        edges = [
            RoadmapEdge(source=u, target=v)
            for u, v in sorted(subgraph.edges())
        ]

        return LearningRoadmap(
            is_acyclic=True,
            target_skills=target_ids,
            ordered_steps=steps,
            phases=phases,
            edges=edges,
            critical_path=critical_path,
            total_estimated_hours=total_hours,
        )
