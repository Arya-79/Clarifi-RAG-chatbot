"""
Object storage abstraction for uploaded PDFs.

Two interchangeable backends behind one interface:

    LocalStorage — writes to the local filesystem (development)
    S3Storage    — writes to Amazon S3 (production)

The Strategy pattern here is doing real work, not ceremony. Storing
uploads on a container's local disk breaks the moment you run more than
one container: a PDF uploaded to instance A is invisible to instance B,
and both copies vanish when the container is replaced. S3 gives every
instance the same durable view.

Which backend is used depends purely on whether S3_BUCKET is set, so the
same image runs locally and in AWS with no code change.
"""

from abc import ABC, abstractmethod
from pathlib import Path

from app.config import Settings, get_settings
from app.utils.logger import get_logger

logger = get_logger(__name__)


class StorageBackend(ABC):
    """Interface every storage backend implements."""

    @abstractmethod
    def save(self, key: str, content: bytes) -> str:
        """Store bytes under `key`. Returns a URI identifying the object."""

    @abstractmethod
    def load(self, key: str) -> bytes:
        """Retrieve the bytes stored under `key`."""

    @abstractmethod
    def delete(self, key: str) -> bool:
        """Remove the object. Returns True if something was deleted."""

    @abstractmethod
    def exists(self, key: str) -> bool:
        """Check whether an object exists without downloading it."""


class LocalStorage(StorageBackend):
    """Filesystem-backed storage for local development."""

    def __init__(self, base_dir: Path):
        self._base = base_dir
        self._base.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self._base / key

    def save(self, key: str, content: bytes) -> str:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        logger.info("file_saved", backend="local", key=key, bytes=len(content))
        return str(path)

    def load(self, key: str) -> bytes:
        return self._path(key).read_bytes()

    def delete(self, key: str) -> bool:
        path = self._path(key)
        if path.exists():
            path.unlink()
            logger.info("file_deleted", backend="local", key=key)
            return True
        return False

    def exists(self, key: str) -> bool:
        return self._path(key).exists()


class S3Storage(StorageBackend):
    """
    Amazon S3-backed storage for production.

    Credentials are resolved by boto3's default provider chain, which
    picks up an IAM role automatically when running on ECS or EC2. That
    is the preferred setup — no long-lived access keys in environment
    variables. Explicit keys are only used if provided, for local
    testing against a real bucket.
    """

    def __init__(self, settings: Settings):
        import boto3

        self._bucket = settings.s3_bucket
        self._prefix = "pdfs/"

        client_kwargs: dict = {"region_name": settings.aws_region}
        if settings.aws_access_key_id and settings.aws_secret_access_key:
            client_kwargs["aws_access_key_id"] = settings.aws_access_key_id
            client_kwargs["aws_secret_access_key"] = settings.aws_secret_access_key

        self._client = boto3.client("s3", **client_kwargs)
        logger.info(
            "s3_storage_initialised",
            bucket=self._bucket,
            region=settings.aws_region,
        )

    def _key(self, key: str) -> str:
        return f"{self._prefix}{key}"

    def save(self, key: str, content: bytes) -> str:
        full_key = self._key(key)
        self._client.put_object(
            Bucket=self._bucket,
            Key=full_key,
            Body=content,
            ContentType="application/pdf",
            # Server-side encryption at rest. Many corporate buckets
            # enforce this via bucket policy and reject unencrypted puts.
            ServerSideEncryption="AES256",
        )
        uri = f"s3://{self._bucket}/{full_key}"
        logger.info("file_saved", backend="s3", key=full_key, bytes=len(content))
        return uri

    def load(self, key: str) -> bytes:
        response = self._client.get_object(Bucket=self._bucket, Key=self._key(key))
        return response["Body"].read()

    def delete(self, key: str) -> bool:
        self._client.delete_object(Bucket=self._bucket, Key=self._key(key))
        logger.info("file_deleted", backend="s3", key=key)
        return True

    def exists(self, key: str) -> bool:
        from botocore.exceptions import ClientError

        try:
            # head_object fetches metadata only — no transfer of the body.
            self._client.head_object(Bucket=self._bucket, Key=self._key(key))
            return True
        except ClientError as exc:
            if exc.response["Error"]["Code"] in ("404", "NoSuchKey"):
                return False
            raise

    def generate_presigned_url(self, key: str, expires_in: int = 3600) -> str:
        """
        Create a time-limited URL for direct browser download.

        This lets the frontend fetch a PDF straight from S3 rather than
        streaming it through the API server, which keeps large file
        transfers off the application's request path entirely.
        """
        return self._client.generate_presigned_url(
            "get_object",
            Params={"Bucket": self._bucket, "Key": self._key(key)},
            ExpiresIn=expires_in,
        )


_storage: StorageBackend | None = None


def get_storage() -> StorageBackend:
    """
    Return the configured storage backend as a singleton.

    S3 when S3_BUCKET is set, local filesystem otherwise. If boto3 is
    missing or S3 initialisation fails, the app falls back to local
    storage and logs a warning rather than refusing to start — a
    misconfigured bucket should not take the whole service down.
    """
    global _storage
    if _storage is not None:
        return _storage

    settings = get_settings()

    if settings.use_s3:
        try:
            _storage = S3Storage(settings)
            return _storage
        except Exception as exc:
            logger.warning(
                "s3_init_failed_falling_back_to_local",
                error=str(exc),
                bucket=settings.s3_bucket,
            )

    _storage = LocalStorage(settings.pdf_storage_path)
    return _storage
