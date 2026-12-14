"""Python AST inspection and GitHub REST API repository fetching service."""

from __future__ import annotations

import ast
import asyncio
import base64
import io
import tokenize
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote, urlparse

import httpx
from pydantic import BaseModel, Field

from app.core.config import settings

FASTAPI_ROUTE_METHODS: frozenset[str] = frozenset(
    {
        "get",
        "post",
        "put",
        "delete",
        "patch",
        "options",
        "head",
        "trace",
        "api_route",
        "websocket",
    }
)

# Mapping from root/prefix module name to (technology_name, category)
DATABASE_IMPORT_CATALOG: dict[str, tuple[str, str]] = {
    "motor": ("Motor (MongoDB Async)", "mongodb"),
    "pymongo": ("PyMongo", "mongodb"),
    "beanie": ("Beanie ODM", "mongodb"),
    "odmantic": ("ODMantic", "mongodb"),
    "mongoengine": ("MongoEngine", "mongodb"),
    "sqlalchemy": ("SQLAlchemy", "sql"),
    "sqlmodel": ("SQLModel", "sql"),
    "asyncpg": ("asyncpg (PostgreSQL)", "postgresql"),
    "psycopg": ("psycopg (PostgreSQL)", "postgresql"),
    "psycopg2": ("psycopg2 (PostgreSQL)", "postgresql"),
    "aiopg": ("aiopg (PostgreSQL)", "postgresql"),
    "aiomysql": ("aiomysql (MySQL)", "mysql"),
    "pymysql": ("PyMySQL", "mysql"),
    "mysql": ("MySQL Connector", "mysql"),
    "sqlite3": ("sqlite3", "sqlite"),
    "aiosqlite": ("aiosqlite", "sqlite"),
    "tortoise": ("Tortoise ORM", "sql"),
    "peewee": ("Peewee ORM", "sql"),
    "databases": ("encode/databases", "sql"),
    "prisma": ("Prisma", "sql"),
    "alembic": ("Alembic", "sql"),
    "pinecone": ("Pinecone", "vector_db"),
    "chromadb": ("ChromaDB", "vector_db"),
    "qdrant_client": ("Qdrant", "vector_db"),
    "weaviate": ("Weaviate", "vector_db"),
    "pymilvus": ("Milvus", "vector_db"),
    "redis": ("Redis", "cache"),
    "aioredis": ("aioredis", "cache"),
    "upstash_redis": ("Upstash Redis", "cache"),
    "neo4j": ("Neo4j", "graph_db"),
    "py2neo": ("py2neo", "graph_db"),
    "supabase": ("Supabase", "baas"),
    "elasticsearch": ("Elasticsearch", "search"),
    "opensearchpy": ("OpenSearch", "search"),
}

IGNORED_REPO_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "env",
        "__pycache__",
        "node_modules",
        ".tox",
        ".mypy_cache",
        ".pytest_cache",
        "site-packages",
        "dist",
        "build",
    }
)

NESTING_NODES: tuple[type[ast.AST], ...] = (
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.Try,
    ast.With,
    ast.AsyncWith,
    ast.Match,
)


class FastAPIRouteInfo(BaseModel):
    """Metadata for a single detected FastAPI/APIRouter endpoint."""

    method: str
    path: str
    function_name: str
    is_async: bool
    router_name: str
    line_number: int


class DatabaseImportInfo(BaseModel):
    """Metadata for a detected database/ORM/vector-store import."""

    module: str
    imported_names: list[str] = Field(default_factory=list)
    technology: str
    category: str
    line_number: int


class FunctionMetrics(BaseModel):
    """AST complexity and async metrics for an individual function or method."""

    name: str
    is_async: bool
    line_number: int
    end_line_number: int | None = None
    cyclomatic_complexity: int
    max_nesting_depth: int
    await_count: int
    parameter_count: int


class ComplexityMetrics(BaseModel):
    """Aggregate complexity and size metrics for a Python source file."""

    total_cyclomatic_complexity: int
    average_cyclomatic_complexity: float
    max_cyclomatic_complexity: int
    max_nesting_depth: int
    total_lines: int
    code_lines: int
    class_count: int
    import_count: int


class FileASTMetrics(BaseModel):
    """Complete AST inspection result for a single Python source file."""

    file_path: str
    syntax_valid: bool = True
    syntax_error: str | None = None
    fastapi_detected: bool = False
    fastapi_routes: list[FastAPIRouteInfo] = Field(default_factory=list)
    total_functions: int = 0
    async_function_count: int = 0
    sync_function_count: int = 0
    async_function_names: list[str] = Field(default_factory=list)
    async_ratio: float = 0.0
    await_count: int = 0
    async_with_count: int = 0
    async_for_count: int = 0
    database_imports: list[DatabaseImportInfo] = Field(default_factory=list)
    database_technologies: list[str] = Field(default_factory=list)
    database_categories: list[str] = Field(default_factory=list)
    imports: list[str] = Field(default_factory=list)
    functions: list[FunctionMetrics] = Field(default_factory=list)
    complexity: ComplexityMetrics


class FetchedPythonFile(BaseModel):
    """A Python source file retrieved from GitHub."""

    path: str
    sha: str
    size: int
    content: str


class RepositoryASTAnalysis(BaseModel):
    """Aggregated AST metrics across all analyzed Python files in a GitHub repository."""

    owner: str
    repo: str
    branch: str
    default_branch: str
    stars: int = 0
    primary_language: str | None = None
    files_discovered: int = 0
    files_analyzed: int = 0
    files_with_syntax_errors: int = 0
    total_fastapi_routes: int = 0
    total_functions: int = 0
    total_async_functions: int = 0
    total_sync_functions: int = 0
    async_ratio: float = 0.0
    total_await_count: int = 0
    database_technologies: list[str] = Field(default_factory=list)
    database_categories: list[str] = Field(default_factory=list)
    total_cyclomatic_complexity: int = 0
    average_cyclomatic_complexity: float = 0.0
    max_cyclomatic_complexity: int = 0
    max_nesting_depth: int = 0
    total_code_lines: int = 0
    file_results: list[FileASTMetrics] = Field(default_factory=list)


class GitHubFetcherError(Exception):
    """Raised when GitHub REST API requests fail or return invalid responses."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class _FunctionBodyAnalyzer(ast.NodeVisitor):
    """Computes McCabe cyclomatic complexity, nesting depth, and await count for a scope.

    Nested `FunctionDef`, `AsyncFunctionDef`, and `ClassDef` bodies are not traversed
    here because they are analyzed independently as separate scope units.

    Cyclomatic complexity starts at 1 and adds:
    - +1 per `If`, `IfExp`, `For`, `AsyncFor`, `While`, `ExceptHandler`
    - +1 per `if` filter clause inside comprehensions
    - +(len(values) - 1) per `BoolOp` (`and` / `or`)
    - +1 per non-wildcard `match_case` in `Match`
    """

    def __init__(self) -> None:
        self.cyclomatic_complexity: int = 1
        self.max_nesting_depth: int = 0
        self.await_count: int = 0
        self._current_depth: int = 0

    def _visit_nested_block(self, node: ast.AST) -> None:
        self._current_depth += 1
        if self._current_depth > self.max_nesting_depth:
            self.max_nesting_depth = self._current_depth
        self.generic_visit(node)
        self._current_depth -= 1

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        return

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        return

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        return

    def visit_Await(self, node: ast.Await) -> None:
        self.await_count += 1
        self.generic_visit(node)

    def visit_If(self, node: ast.If) -> None:
        self.cyclomatic_complexity += 1
        self._current_depth += 1
        if self._current_depth > self.max_nesting_depth:
            self.max_nesting_depth = self._current_depth

        self.visit(node.test)
        for stmt in node.body:
            self.visit(stmt)

        # Keep `elif` chains at the same logical nesting level as their parent `if`.
        if len(node.orelse) == 1 and isinstance(node.orelse[0], ast.If):
            self._visit_elif(node.orelse[0])
        else:
            for stmt in node.orelse:
                self.visit(stmt)

        self._current_depth -= 1

    def _visit_elif(self, node: ast.If) -> None:
        self.cyclomatic_complexity += 1
        self.visit(node.test)
        for stmt in node.body:
            self.visit(stmt)
        if len(node.orelse) == 1 and isinstance(node.orelse[0], ast.If):
            self._visit_elif(node.orelse[0])
        else:
            for stmt in node.orelse:
                self.visit(stmt)

    def visit_IfExp(self, node: ast.IfExp) -> None:
        self.cyclomatic_complexity += 1
        self.generic_visit(node)

    def visit_For(self, node: ast.For) -> None:
        self.cyclomatic_complexity += 1
        self._visit_nested_block(node)

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        self.cyclomatic_complexity += 1
        self._visit_nested_block(node)

    def visit_While(self, node: ast.While) -> None:
        self.cyclomatic_complexity += 1
        self._visit_nested_block(node)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        self.cyclomatic_complexity += 1
        self.generic_visit(node)

    def visit_Try(self, node: ast.Try) -> None:
        self._visit_nested_block(node)

    def visit_With(self, node: ast.With) -> None:
        self._visit_nested_block(node)

    def visit_AsyncWith(self, node: ast.AsyncWith) -> None:
        self._visit_nested_block(node)

    def visit_Match(self, node: ast.Match) -> None:
        for case in node.cases:
            is_wildcard = (
                isinstance(case.pattern, ast.MatchAs)
                and case.pattern.name is None
                and case.pattern.pattern is None
                and case.guard is None
            )
            if not is_wildcard:
                self.cyclomatic_complexity += 1
        self._visit_nested_block(node)

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        if len(node.values) > 1:
            self.cyclomatic_complexity += len(node.values) - 1
        self.generic_visit(node)

    def _count_comprehension_ifs(self, generators: list[ast.comprehension]) -> None:
        for gen in generators:
            self.cyclomatic_complexity += len(gen.ifs)

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._count_comprehension_ifs(node.generators)
        self.generic_visit(node)

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self._count_comprehension_ifs(node.generators)
        self.generic_visit(node)

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self._count_comprehension_ifs(node.generators)
        self.generic_visit(node)

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        self._count_comprehension_ifs(node.generators)
        self.generic_visit(node)


@dataclass
class _RouterInstance:
    """Tracks FastAPI or APIRouter variable definitions in the same module."""

    name: str
    prefix: str = ""


class PythonASTVisitor(ast.NodeVisitor):
    """AST visitor extracting FastAPI routes, async usage, database imports, and complexity."""

    def __init__(self) -> None:
        self.imports_fastapi: bool = False
        self.fastapi_routes: list[FastAPIRouteInfo] = []
        self.functions: list[FunctionMetrics] = []
        self.database_imports: list[DatabaseImportInfo] = []
        self.imports: list[str] = []
        self.class_count: int = 0
        self.import_count: int = 0
        self.await_count: int = 0
        self.async_with_count: int = 0
        self.async_for_count: int = 0

        self._scope_stack: list[str] = []
        self._fastapi_aliases: set[str] = {"FastAPI", "APIRouter"}
        self._router_instances: dict[str, _RouterInstance] = {}
        self._module_branch_complexity: int = 0
        self._module_max_nesting: int = 0

    def _qualified_name(self, name: str) -> str:
        if not self._scope_stack:
            return name
        return ".".join([*self._scope_stack, name])

    def _match_database_module(self, module_name: str) -> tuple[str, str] | None:
        if module_name in DATABASE_IMPORT_CATALOG:
            return DATABASE_IMPORT_CATALOG[module_name]
        root = module_name.split(".", 1)[0]
        return DATABASE_IMPORT_CATALOG.get(root)

    def visit_Import(self, node: ast.Import) -> None:
        self.import_count += len(node.names)
        for alias in node.names:
            module_name = alias.name
            self.imports.append(module_name)
            if module_name == "fastapi" or module_name.startswith("fastapi."):
                self.imports_fastapi = True

            db_match = self._match_database_module(module_name)
            if db_match is not None:
                tech, category = db_match
                self.database_imports.append(
                    DatabaseImportInfo(
                        module=module_name,
                        imported_names=[alias.asname or module_name],
                        technology=tech,
                        category=category,
                        line_number=node.lineno,
                    )
                )
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        module_name = node.module or ""
        imported = [alias.name for alias in node.names]
        self.import_count += max(len(imported), 1)
        if module_name:
            self.imports.append(module_name)

        if module_name == "fastapi" or module_name.startswith("fastapi."):
            self.imports_fastapi = True
            for alias in node.names:
                if alias.name in {"FastAPI", "APIRouter"}:
                    self._fastapi_aliases.add(alias.asname or alias.name)

        db_match = self._match_database_module(module_name) if module_name else None
        if db_match is not None:
            tech, category = db_match
            self.database_imports.append(
                DatabaseImportInfo(
                    module=module_name,
                    imported_names=imported,
                    technology=tech,
                    category=category,
                    line_number=node.lineno,
                )
            )
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        if isinstance(node.value, ast.Call):
            func_name = self._extract_callable_name(node.value.func)
            if func_name in self._fastapi_aliases or func_name.endswith(("FastAPI", "APIRouter")):
                prefix = self._extract_string_kwarg(node.value, "prefix") or ""
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        self._router_instances[target.id] = _RouterInstance(
                            name=target.id,
                            prefix=prefix,
                        )
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.class_count += 1
        self._scope_stack.append(node.name)
        self.generic_visit(node)
        self._scope_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._inspect_function(node, is_async=False)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._inspect_function(node, is_async=True)

    def visit_Await(self, node: ast.Await) -> None:
        self.await_count += 1
        self.generic_visit(node)

    def visit_AsyncWith(self, node: ast.AsyncWith) -> None:
        self.async_with_count += 1
        self.generic_visit(node)

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        self.async_for_count += 1
        self.generic_visit(node)

    def analyze_module_level_complexity(self, tree: ast.Module) -> tuple[int, int]:
        """Measure decision points and nesting depth in top-level module statements."""
        analyzer = _FunctionBodyAnalyzer()
        for stmt in tree.body:
            if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                analyzer.visit(stmt)
        self._module_branch_complexity = max(analyzer.cyclomatic_complexity - 1, 0)
        self._module_max_nesting = analyzer.max_nesting_depth
        return self._module_branch_complexity, self._module_max_nesting

    def _inspect_function(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        *,
        is_async: bool,
    ) -> None:
        qual_name = self._qualified_name(node.name)
        self._extract_fastapi_routes(node, qual_name=qual_name, is_async=is_async)

        body_analyzer = _FunctionBodyAnalyzer()
        for stmt in node.body:
            body_analyzer.visit(stmt)

        param_count = (
            len(node.args.posonlyargs)
            + len(node.args.args)
            + len(node.args.kwonlyargs)
            + (1 if node.args.vararg else 0)
            + (1 if node.args.kwarg else 0)
        )

        self.functions.append(
            FunctionMetrics(
                name=qual_name,
                is_async=is_async,
                line_number=node.lineno,
                end_line_number=getattr(node, "end_lineno", None),
                cyclomatic_complexity=body_analyzer.cyclomatic_complexity,
                max_nesting_depth=body_analyzer.max_nesting_depth,
                await_count=body_analyzer.await_count,
                parameter_count=param_count,
            )
        )

        # Visit nested functions/classes inside this function so they are recorded too.
        self._scope_stack.append(node.name)
        for stmt in node.body:
            self.visit(stmt)
        self._scope_stack.pop()

    def _extract_fastapi_routes(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        *,
        qual_name: str,
        is_async: bool,
    ) -> None:
        for decorator in node.decorator_list:
            if not isinstance(decorator, ast.Call):
                continue
            if not isinstance(decorator.func, ast.Attribute):
                continue

            attr_name = decorator.func.attr
            if attr_name not in FASTAPI_ROUTE_METHODS:
                continue

            router_name = self._extract_callable_name(decorator.func.value)
            is_known_router = (
                router_name in self._router_instances
                or self.imports_fastapi
                or router_name in {"app", "router", "api_router"}
                or router_name.endswith("router")
            )
            if not is_known_router:
                continue

            raw_path = self._extract_route_path(decorator)
            router_instance = self._router_instances.get(router_name)
            prefix = router_instance.prefix if router_instance else ""
            full_path = self._combine_route_paths(prefix, raw_path)

            methods = self._resolve_http_methods(attr_name, decorator)
            for method in methods:
                self.fastapi_routes.append(
                    FastAPIRouteInfo(
                        method=method,
                        path=full_path,
                        function_name=qual_name,
                        is_async=is_async,
                        router_name=router_name,
                        line_number=node.lineno,
                    )
                )

    @staticmethod
    def _extract_callable_name(node: ast.AST) -> str:
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            parent = PythonASTVisitor._extract_callable_name(node.value)
            return f"{parent}.{node.attr}" if parent else node.attr
        return ""

    @staticmethod
    def _extract_string_kwarg(call: ast.Call, kwarg_name: str) -> str | None:
        for kw in call.keywords:
            if kw.arg == kwarg_name and isinstance(kw.value, ast.Constant):
                if isinstance(kw.value.value, str):
                    return kw.value.value
        return None

    @staticmethod
    def _extract_route_path(call: ast.Call) -> str:
        if call.args:
            first_arg = call.args[0]
            if isinstance(first_arg, ast.Constant) and isinstance(first_arg.value, str):
                return first_arg.value
            return "<dynamic>"
        kw_path = PythonASTVisitor._extract_string_kwarg(call, "path")
        return kw_path if kw_path is not None else "<dynamic>"

    @staticmethod
    def _combine_route_paths(prefix: str, path: str) -> str:
        if not prefix or path == "<dynamic>":
            return path
        clean_prefix = prefix.rstrip("/")
        clean_path = path if path.startswith("/") else f"/{path}"
        combined = f"{clean_prefix}{clean_path}"
        return combined or "/"

    @staticmethod
    def _resolve_http_methods(attr_name: str, call: ast.Call) -> list[str]:
        if attr_name == "api_route":
            for kw in call.keywords:
                if kw.arg == "methods" and isinstance(kw.value, (ast.List, ast.Tuple, ast.Set)):
                    extracted = [
                        elt.value.upper()
                        for elt in kw.value.elts
                        if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                    ]
                    if extracted:
                        return extracted
            return ["GET"]
        return [attr_name.upper()]


def _count_code_lines(source: str) -> int:
    """Count non-empty, non-comment source lines using Python's tokenizer."""
    code_line_numbers: set[int] = set()
    try:
        tokens = tokenize.generate_tokens(io.StringIO(source).readline)
        ignored_types = {
            tokenize.NL,
            tokenize.NEWLINE,
            tokenize.INDENT,
            tokenize.DEDENT,
            tokenize.COMMENT,
            tokenize.ENCODING,
            tokenize.ENDMARKER,
        }
        for tok in tokens:
            if tok.type not in ignored_types and tok.string.strip():
                for line_no in range(tok.start[0], tok.end[0] + 1):
                    code_line_numbers.add(line_no)
        return len(code_line_numbers)
    except tokenize.TokenError:
        return sum(1 for line in source.splitlines() if line.strip() and not line.lstrip().startswith("#"))


def analyze_python_source(source: str, file_path: str = "<string>") -> FileASTMetrics:
    """Parse Python source code with `ast` and return extracted structural and complexity metrics."""
    total_lines = len(source.splitlines())
    code_lines = _count_code_lines(source)

    try:
        tree = ast.parse(source, filename=file_path)
    except SyntaxError as exc:
        return FileASTMetrics(
            file_path=file_path,
            syntax_valid=False,
            syntax_error=f"{exc.msg} (line {exc.lineno})",
            complexity=ComplexityMetrics(
                total_cyclomatic_complexity=0,
                average_cyclomatic_complexity=0.0,
                max_cyclomatic_complexity=0,
                max_nesting_depth=0,
                total_lines=total_lines,
                code_lines=code_lines,
                class_count=0,
                import_count=0,
            ),
        )

    visitor = PythonASTVisitor()
    visitor.visit(tree)
    module_branches, module_nesting = visitor.analyze_module_level_complexity(tree)

    total_functions = len(visitor.functions)
    async_names = [fn.name for fn in visitor.functions if fn.is_async]
    async_count = len(async_names)
    sync_count = total_functions - async_count
    async_ratio = round(async_count / total_functions, 4) if total_functions > 0 else 0.0

    fn_complexities = [fn.cyclomatic_complexity for fn in visitor.functions]
    total_cyclomatic = sum(fn_complexities) + module_branches
    avg_cyclomatic = round(sum(fn_complexities) / total_functions, 2) if total_functions > 0 else float(module_branches)
    max_cyclomatic = max(fn_complexities, default=module_branches)
    max_nesting = max(
        [fn.max_nesting_depth for fn in visitor.functions] + [module_nesting],
        default=0,
    )

    unique_technologies = list(dict.fromkeys(item.technology for item in visitor.database_imports))
    unique_categories = list(dict.fromkeys(item.category for item in visitor.database_imports))
    unique_imports = list(dict.fromkeys(visitor.imports))

    return FileASTMetrics(
        file_path=file_path,
        syntax_valid=True,
        fastapi_detected=visitor.imports_fastapi or len(visitor.fastapi_routes) > 0,
        fastapi_routes=visitor.fastapi_routes,
        total_functions=total_functions,
        async_function_count=async_count,
        sync_function_count=sync_count,
        async_function_names=async_names,
        async_ratio=async_ratio,
        await_count=visitor.await_count,
        async_with_count=visitor.async_with_count,
        async_for_count=visitor.async_for_count,
        database_imports=visitor.database_imports,
        database_technologies=unique_technologies,
        database_categories=unique_categories,
        imports=unique_imports,
        functions=visitor.functions,
        complexity=ComplexityMetrics(
            total_cyclomatic_complexity=total_cyclomatic,
            average_cyclomatic_complexity=avg_cyclomatic,
            max_cyclomatic_complexity=max_cyclomatic,
            max_nesting_depth=max_nesting,
            total_lines=total_lines,
            code_lines=code_lines,
            class_count=visitor.class_count,
            import_count=visitor.import_count,
        ),
    )


def parse_github_repo_identifier(repo_identifier: str) -> tuple[str, str]:
    """Parse `owner/repo` or a full `https://github.com/owner/repo` URL into `(owner, repo)`."""
    cleaned = repo_identifier.strip()
    if not cleaned:
        raise ValueError("Repository identifier cannot be empty.")

    if cleaned.startswith(("http://", "https://")):
        parsed = urlparse(cleaned)
        if parsed.netloc.lower() not in {"github.com", "www.github.com"}:
            raise ValueError(f"Unsupported GitHub host: {parsed.netloc}")
        parts = [part for part in parsed.path.strip("/").split("/") if part]
    else:
        parts = [part for part in cleaned.strip("/").split("/") if part]

    if len(parts) < 2:
        raise ValueError(
            f"Invalid GitHub repository identifier '{repo_identifier}'. Expected 'owner/repo' or GitHub URL."
        )

    owner = parts[0]
    repo = parts[1].removesuffix(".git")
    if not owner or not repo:
        raise ValueError(f"Invalid GitHub repository identifier '{repo_identifier}'.")
    return owner, repo


def _is_ignored_path(path: str) -> bool:
    parts = path.split("/")
    return any(part in IGNORED_REPO_DIRS for part in parts[:-1])


class GitHubRepoFetcher:
    """Async GitHub REST API client for fetching repository Python files."""

    def __init__(
        self,
        token: str | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
        max_concurrent: int | None = None,
    ) -> None:
        self.token = token if token is not None else settings.GITHUB_TOKEN
        self.base_url = (base_url or settings.GITHUB_API_BASE_URL).rstrip("/")
        self.timeout = timeout or settings.GITHUB_REQUEST_TIMEOUT_SECONDS
        self.max_concurrent = max_concurrent or settings.GITHUB_MAX_CONCURRENT_REQUESTS

    def _build_headers(self) -> dict[str, str]:
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "AI-Student-Skill-Gap-Analyzer",
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    async def _get_json(self, client: httpx.AsyncClient, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        response = await client.get(path, params=params)
        if response.status_code == 404:
            raise GitHubFetcherError(f"GitHub resource not found: {path}", status_code=404)
        if response.status_code in {403, 429}:
            remaining = response.headers.get("X-RateLimit-Remaining")
            if remaining == "0" or response.status_code == 429:
                raise GitHubFetcherError(
                    "GitHub REST API rate limit exceeded. Configure GITHUB_TOKEN for higher limits.",
                    status_code=response.status_code,
                )
            raise GitHubFetcherError(
                f"GitHub REST API access denied ({response.status_code}) for {path}",
                status_code=response.status_code,
            )
        if response.status_code >= 400:
            raise GitHubFetcherError(
                f"GitHub REST API error {response.status_code} for {path}: {response.text}",
                status_code=response.status_code,
            )
        return response.json()

    async def fetch_repo_metadata(
        self,
        client: httpx.AsyncClient,
        owner: str,
        repo: str,
    ) -> dict[str, Any]:
        """Fetch repository metadata from `GET /repos/{owner}/{repo}`."""
        return await self._get_json(client, f"/repos/{owner}/{repo}")

    async def fetch_python_tree_entries(
        self,
        client: httpx.AsyncClient,
        owner: str,
        repo: str,
        branch: str,
    ) -> list[dict[str, Any]]:
        """Fetch recursive git tree and return `.py` blob entries outside ignored directories."""
        encoded_branch = quote(branch, safe="")
        data = await self._get_json(
            client,
            f"/repos/{owner}/{repo}/git/trees/{encoded_branch}",
            params={"recursive": "1"},
        )
        entries = data.get("tree", [])
        return [
            entry
            for entry in entries
            if entry.get("type") == "blob"
            and str(entry.get("path", "")).endswith(".py")
            and not _is_ignored_path(str(entry.get("path", "")))
        ]

    async def fetch_file_content(
        self,
        client: httpx.AsyncClient,
        owner: str,
        repo: str,
        path: str,
        ref: str,
        blob_sha: str | None = None,
    ) -> FetchedPythonFile:
        """Fetch and decode a Python file using the GitHub Contents API (with Blob fallback)."""
        encoded_path = quote(path, safe="/")
        payload = await self._get_json(
            client,
            f"/repos/{owner}/{repo}/contents/{encoded_path}",
            params={"ref": ref},
        )
        raw_content = payload.get("content")
        encoding = payload.get("encoding")

        if raw_content and encoding == "base64":
            decoded_bytes = base64.b64decode(raw_content)
        elif blob_sha or payload.get("sha"):
            sha = blob_sha or payload["sha"]
            blob_payload = await self._get_json(client, f"/repos/{owner}/{repo}/git/blobs/{sha}")
            blob_content = blob_payload.get("content", "")
            decoded_bytes = base64.b64decode(blob_content)
        else:
            raise GitHubFetcherError(f"Unable to decode file content for '{path}'.")

        text = decoded_bytes.decode("utf-8", errors="replace")
        return FetchedPythonFile(
            path=path,
            sha=str(payload.get("sha") or blob_sha or ""),
            size=int(payload.get("size") or len(decoded_bytes)),
            content=text,
        )

    async def fetch_repository_python_files(
        self,
        repo_identifier: str,
        *,
        branch: str | None = None,
        max_files: int | None = None,
    ) -> tuple[dict[str, Any], str, int, list[FetchedPythonFile]]:
        """Fetch metadata and Python source files for a GitHub repository."""
        owner, repo = parse_github_repo_identifier(repo_identifier)
        file_limit = max_files or settings.GITHUB_MAX_FILES_PER_REPO

        async with httpx.AsyncClient(
            base_url=self.base_url,
            headers=self._build_headers(),
            timeout=self.timeout,
        ) as client:
            metadata = await self.fetch_repo_metadata(client, owner, repo)
            default_branch = str(metadata.get("default_branch") or "main")
            target_branch = branch or default_branch

            tree_entries = await self.fetch_python_tree_entries(client, owner, repo, target_branch)
            discovered_count = len(tree_entries)
            selected_entries = tree_entries[:file_limit]

            semaphore = asyncio.Semaphore(self.max_concurrent)

            async def _fetch_one(entry: dict[str, Any]) -> FetchedPythonFile:
                async with semaphore:
                    return await self.fetch_file_content(
                        client=client,
                        owner=owner,
                        repo=repo,
                        path=str(entry["path"]),
                        ref=target_branch,
                        blob_sha=entry.get("sha"),
                    )

            fetched_files = await asyncio.gather(*(_fetch_one(entry) for entry in selected_entries))
            return metadata, target_branch, discovered_count, list(fetched_files)


async def analyze_github_repository(
    repo_identifier: str,
    *,
    branch: str | None = None,
    max_files: int | None = None,
    token: str | None = None,
) -> RepositoryASTAnalysis:
    """Fetch a GitHub repository via REST API and analyze all discovered Python files."""
    owner, repo = parse_github_repo_identifier(repo_identifier)
    fetcher = GitHubRepoFetcher(token=token)
    metadata, target_branch, discovered_count, files = await fetcher.fetch_repository_python_files(
        repo_identifier,
        branch=branch,
        max_files=max_files,
    )

    file_results = [analyze_python_source(item.content, file_path=item.path) for item in files]
    valid_files = [result for result in file_results if result.syntax_valid]

    total_routes = sum(len(result.fastapi_routes) for result in valid_files)
    total_functions = sum(result.total_functions for result in valid_files)
    total_async = sum(result.async_function_count for result in valid_files)
    total_sync = sum(result.sync_function_count for result in valid_files)
    total_awaits = sum(result.await_count for result in valid_files)
    total_code_lines = sum(result.complexity.code_lines for result in file_results)

    all_fn_complexities = [
        fn.cyclomatic_complexity
        for result in valid_files
        for fn in result.functions
    ]
    total_complexity = sum(result.complexity.total_cyclomatic_complexity for result in valid_files)
    avg_complexity = (
        round(sum(all_fn_complexities) / len(all_fn_complexities), 2)
        if all_fn_complexities
        else 0.0
    )
    max_complexity = max(
        (result.complexity.max_cyclomatic_complexity for result in valid_files),
        default=0,
    )
    max_nesting = max(
        (result.complexity.max_nesting_depth for result in valid_files),
        default=0,
    )

    technologies = list(
        dict.fromkeys(tech for result in valid_files for tech in result.database_technologies)
    )
    categories = list(
        dict.fromkeys(cat for result in valid_files for cat in result.database_categories)
    )

    return RepositoryASTAnalysis(
        owner=owner,
        repo=repo,
        branch=target_branch,
        default_branch=str(metadata.get("default_branch") or target_branch),
        stars=int(metadata.get("stargazers_count") or 0),
        primary_language=metadata.get("language"),
        files_discovered=discovered_count,
        files_analyzed=len(file_results),
        files_with_syntax_errors=len(file_results) - len(valid_files),
        total_fastapi_routes=total_routes,
        total_functions=total_functions,
        total_async_functions=total_async,
        total_sync_functions=total_sync,
        async_ratio=round(total_async / total_functions, 4) if total_functions > 0 else 0.0,
        total_await_count=total_awaits,
        database_technologies=technologies,
        database_categories=categories,
        total_cyclomatic_complexity=total_complexity,
        average_cyclomatic_complexity=avg_complexity,
        max_cyclomatic_complexity=max_complexity,
        max_nesting_depth=max_nesting,
        total_code_lines=total_code_lines,
        file_results=file_results,
    )
