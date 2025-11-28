import logging
from contextlib import contextmanager
from typing import Any

try:
    from azure.cosmos import CosmosClient, PartitionKey, ThroughputProperties, exceptions  # type: ignore[import]
except ImportError as exc:  # pragma: no cover - import guard
    msg = (
        "azure-cosmos is required for CosmosDB benchmarking. "
        "Install via `pip install 'vectordb-bench[cosmosdb]'`."
    )
    raise RuntimeError(msg) from exc

from ..api import Filter, FilterOp, VectorDB
from .config import CosmosDBCaseConfig

log = logging.getLogger(__name__)


class CosmosDBNoSQL(VectorDB):
    supported_filter_types = [FilterOp.NonFilter, FilterOp.NumGE]

    def __init__(
        self,
        dim: int,
        db_config: dict,
        db_case_config: CosmosDBCaseConfig | None,
        collection_name: str | None = None,
        drop_old: bool = False,
        **kwargs: Any,  # noqa: ARG002
    ):
        self.dim = dim
        self.db_config = db_config
        self.case_config = db_case_config or CosmosDBCaseConfig()
        self.container_name = collection_name or self.db_config["container"]

        self.endpoint = self.db_config["endpoint"]
        self.key = self.db_config["key"]
        self.database_name = self.db_config["database"]
        self.throughput = self.db_config.get("throughput")
        self.consistency_level = self.db_config.get("consistency_level")

        self.partition_key = self.case_config.partition_key_path
        self.vector_field = self.case_config.vector_field
        self.metadata_field = self.case_config.metadata_field
        self.bulk_concurrency = self.case_config.bulk_concurrency

        self.client = None
        self.database = None
        self.container = None

        admin_client = self._build_client()
        try:
            database = admin_client.create_database_if_not_exists(id=self.database_name)
            if drop_old:
                try:
                    database.delete_container(self.container_name)
                    log.info("Dropped existing CosmosDB container %s", self.container_name)
                except exceptions.CosmosResourceNotFoundError:
                    log.debug("CosmosDB container %s did not exist", self.container_name)
            policy = self._indexing_policy()
            embedding_policy = self.case_config.vector_embedding_policy(self.dim)
            container_kwargs = {
                "id": self.container_name,
                "partition_key": PartitionKey(path=self.partition_key),
                "indexing_policy": policy,
                "vector_embedding_policy": embedding_policy,
            }
            throughput_setting = self._container_throughput()
            if throughput_setting is not None:
                container_kwargs["offer_throughput"] = throughput_setting
            self.container = database.create_container_if_not_exists(**container_kwargs)
            log.info("CosmosDB container %s ready", self.container_name)
        finally:
            self._safe_close(admin_client)
            self.container = None

    def _build_client(self) -> CosmosClient:
        client_kwargs = {"url": self.endpoint, "credential": self.key}
        if self.consistency_level:
            client_kwargs["consistency_level"] = self.consistency_level
        return CosmosClient(**client_kwargs)

    def _indexing_policy(self) -> dict:
        return self.case_config.index_param()

    def _container_throughput(self) -> int | ThroughputProperties | None:
        throughput = self.throughput
        if throughput is None:
            return None
        if isinstance(throughput, (int, float)):
            return int(throughput)
        if isinstance(throughput, dict):
            autoscale_max = (
                throughput.get("auto_scale_max_throughput")
                or throughput.get("autoscale_max_throughput")
                or throughput.get("max_throughput")
                or throughput.get("maxThroughput")
            )
            increment = (
                throughput.get("auto_scale_increment_percent")
                or throughput.get("autoscale_increment_percent")
                or throughput.get("increment_percent")
                or throughput.get("incrementPercent")
            )
            if autoscale_max is None:
                msg = "Autoscale throughput dict requires 'auto_scale_max_throughput'."
                raise ValueError(msg)
            props = ThroughputProperties(auto_scale_max_throughput=int(autoscale_max))
            if increment is not None:
                props.auto_scale_increment_percent = int(increment)
            return props
        if isinstance(throughput, str):
            text = throughput.strip()
            if text.lower().startswith("autoscale"):
                parts = text.split(":", maxsplit=1)
                if len(parts) == 2 and parts[1].strip():
                    return ThroughputProperties(auto_scale_max_throughput=int(parts[1].strip()))
                msg = "Autoscale throughput string must be 'autoscale:<max_ru>'."
                raise ValueError(msg)
        msg = "throughput must be an int or autoscale description (dict or 'autoscale:<max>')."
        raise TypeError(msg)

    @contextmanager
    def init(self):
        self.client = self._build_client()
        self.database = self.client.get_database_client(self.database_name)
        self.container = self.database.get_container_client(self.container_name)
        try:
            yield
        finally:
            if self.client:
                self._safe_close(self.client)
            self.client = None
            self.database = None
            self.container = None

    def need_normalize_cosine(self) -> bool:
        return False

    def prepare_filter(self, filters: Filter):  # noqa: ARG002
        return

    def optimize(self, data_size: int | None = None):  # noqa: ARG002
        log.info("CosmosDB NoSQL uses automatic indexing; no optimize step required.")

    def insert_embeddings(
        self,
        embeddings: list[list[float]],
        metadata: list[int],
        labels_data: list[str] | None = None,
        **kwargs: Any,  # noqa: ARG002
    ) -> tuple[int, Exception | None]:
        assert self.container is not None
        operations = []
        for idx, (embedding, meta) in enumerate(zip(embeddings, metadata, strict=False)):
            item = {
                "id": str(meta),
                self.vector_field: embedding,
                self.metadata_field: meta,
            }
            if labels_data and idx < len(labels_data):
                item["labels"] = labels_data[idx]
            operations.append({"operationType": "Upsert", "resourceBody": item})

        try:
            if operations:
                self.container.execute_bulk_operations(operations, max_concurrency=self.bulk_concurrency)
        except AttributeError:
            # Fallback for older azure-cosmos versions without bulk support
            for op in operations:
                self.container.upsert_item(op["resourceBody"])
        except Exception as exc:  # pragma: no cover - network errors
            log.exception("Failed to insert documents into CosmosDB")
            return 0, exc

        return len(operations), None

    def _build_query(self, k: int, filters: dict | None) -> tuple[str, list[dict]]:
        base_query = (
            f"SELECT TOP {k} c.id, c.{self.metadata_field} FROM c "
            f"ORDER BY VectorDistance(c.{self.vector_field}, @vector)"
        )
        parameters = [{"name": "@vector", "value": None}]
        if filters and "metadata" in filters:
            base_query = (
                f"SELECT TOP {k} c.id, c.{self.metadata_field} FROM c "
                f"WHERE c.{self.metadata_field} >= @metadata "
                f"ORDER BY VectorDistance(c.{self.vector_field}, @vector)"
            )
            parameters.append({"name": "@metadata", "value": int(filters["metadata"])})
        return base_query, parameters

    def search_embedding(
        self,
        query: list[float],
        k: int = 100,
        filters: dict | None = None,
        **kwargs: Any,  # noqa: ARG002
    ) -> list[int]:
        assert self.container is not None

        cosmos_query, parameters = self._build_query(k, filters)
        parameters[0]["value"] = query
        iterator = self.container.query_items(
            query=cosmos_query,
            parameters=parameters,
            enable_cross_partition_query=True,
        )
        return [int(doc["id"]) for doc in iterator]

    @staticmethod
    def _safe_close(client: CosmosClient | None) -> None:
        if client is None:
            return
        close = getattr(client, "close", None)
        if callable(close):
            close()

