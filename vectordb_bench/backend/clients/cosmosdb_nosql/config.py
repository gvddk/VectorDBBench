from enum import Enum

from pydantic import BaseModel, SecretStr

from ..api import DBCaseConfig, DBConfig, MetricType


class CosmosVectorIndexType(str, Enum):
    FLAT = "flat"
    QUANTIZED_FLAT = "quantizedFlat"
    DISKANN = "diskANN"


class CosmosDBConfig(DBConfig, BaseModel):
    endpoint: str
    key: SecretStr
    database: str
    container: str = "vectordb_bench"
    throughput: int | str | dict[str, int | None] | None = None
    consistency_level: str | None = None

    def to_dict(self) -> dict:
        return {
            "endpoint": self.endpoint,
            "key": self.key.get_secret_value(),
            "database": self.database,
            "container": self.container,
            "throughput": self.throughput,
            "consistency_level": self.consistency_level,
        }


class CosmosDBCaseConfig(BaseModel, DBCaseConfig):
    vector_field: str = "vector"
    metadata_field: str = "metadata"
    partition_key_path: str = "/id"
    metric_type: MetricType = MetricType.COSINE
    index_type: CosmosVectorIndexType = CosmosVectorIndexType.QUANTIZED_FLAT
    num_lists: int = 1
    vector_data_type: str = "float32"
    quantization_data_type: str = "int8"
    bulk_concurrency: int = 4

    def _metric_name(self) -> str:
        if self.metric_type == MetricType.L2:
            return "euclidean"
        if self.metric_type == MetricType.IP:
            return "dotProduct"
        return "cosine"

    @property
    def vector_path(self) -> str:
        return f"/{self.vector_field}"

    def _vector_index(self) -> dict:
        vector_index: dict[str, str | int] = {
            "path": self.vector_path,
            "type": self.index_type.value,
        }

        if self.index_type in {
            CosmosVectorIndexType.FLAT,
            CosmosVectorIndexType.QUANTIZED_FLAT,
        }:
            vector_index.update(
                {
                    "numLists": self.num_lists,
                    "similarity": self._metric_name(),
                    "vectorDataType": self.vector_data_type,
                },
            )

        if self.index_type == CosmosVectorIndexType.QUANTIZED_FLAT:
            vector_index["quantizationDataType"] = self.quantization_data_type

        return vector_index

    def index_param(self) -> dict:
        return {
            "indexingMode": "consistent",
            "automatic": True,
            "includedPaths": [{"path": "/*"}],
            "excludedPaths": [{"path": '/"_etag"/?'}],
            "vectorIndexes": [
                self._vector_index(),
            ],
        }

    def search_param(self) -> dict:
        return {
            "vector_field": self.vector_field,
            "metadata_field": self.metadata_field,
            "metric": self._metric_name(),
        }

    def vector_embedding_policy(self, dimensions: int) -> dict:
        return {
            "vectorEmbeddings": [
                {
                    "path": self.vector_path,
                    "dataType": self.vector_data_type,
                    "dimensions": dimensions,
                    "distanceFunction": self._metric_name(),
                },
            ],
        }

