"""Async MongoDB connection management via Motor."""

from collections.abc import AsyncIterator
from urllib.parse import quote_plus, unquote_plus

from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorCollection, AsyncIOMotorDatabase

from app.core.config import settings


def sanitize_mongo_uri(uri: str) -> str:
    """Percent-encode MongoDB username and password per RFC 3986 if unescaped."""
    if "://" not in uri:
        return uri
    scheme, remainder = uri.split("://", 1)
    if "@" not in remainder:
        return uri

    userinfo, host_and_path = remainder.rsplit("@", 1)
    if ":" in userinfo:
        raw_user, raw_password = userinfo.split(":", 1)
        encoded_user = quote_plus(unquote_plus(raw_user))
        encoded_password = quote_plus(unquote_plus(raw_password))
        return f"{scheme}://{encoded_user}:{encoded_password}@{host_and_path}"

    encoded_user = quote_plus(unquote_plus(userinfo))
    return f"{scheme}://{encoded_user}@{host_and_path}"


class MongoDatabaseManager:
    """Manages the lifecycle of the async Motor client and database handle."""

    def __init__(self) -> None:
        self._client: AsyncIOMotorClient | None = None
        self._db: AsyncIOMotorDatabase | None = None

    @property
    def client(self) -> AsyncIOMotorClient:
        """Return the active Motor client, connecting lazily if needed."""
        if self._client is None:
            self.connect()
        assert self._client is not None
        return self._client

    @property
    def db(self) -> AsyncIOMotorDatabase:
        """Return the active Motor database, connecting lazily if needed."""
        if self._db is None:
            self.connect()
        assert self._db is not None
        return self._db

    def connect(
        self,
        uri: str | None = None,
        db_name: str | None = None,
    ) -> AsyncIOMotorDatabase:
        """Initialize the Motor client and select the target database."""
        target_uri = sanitize_mongo_uri(uri or settings.MONGODB_URI)
        target_db = db_name or settings.MONGODB_DB_NAME

        self._client = AsyncIOMotorClient(
            target_uri,
            maxPoolSize=settings.MONGODB_MAX_POOL_SIZE,
            serverSelectionTimeoutMS=settings.MONGODB_SERVER_SELECTION_TIMEOUT_MS,
        )
        self._db = self._client[target_db]
        return self._db

    async def ping(self) -> bool:
        """Verify live connectivity to MongoDB by running the `ping` command."""
        result = await self.db.command("ping")
        return bool(result.get("ok"))

    async def ensure_indexes(self) -> None:
        """Create indexes on core collections for performant lookups."""
        await self.db["students"].create_index("github_username", unique=True, sparse=True)
        await self.db["repositories"].create_index(
            [("owner", 1), ("name", 1)],
            unique=True,
        )
        await self.db["analyses"].create_index([("student_id", 1), ("created_at", -1)])

    def get_collection(self, name: str) -> AsyncIOMotorCollection:
        """Return a typed handle to a MongoDB collection."""
        return self.db[name]

    def close(self) -> None:
        """Close the Motor client connection pool if open."""
        if self._client is not None:
            self._client.close()
            self._client = None
            self._db = None


db_manager = MongoDatabaseManager()


def get_database() -> AsyncIOMotorDatabase:
    """Return the configured AsyncIOMotorDatabase instance."""
    return db_manager.db


async def get_db() -> AsyncIterator[AsyncIOMotorDatabase]:
    """FastAPI dependency yielding the active MongoDB database handle."""
    yield get_database()
