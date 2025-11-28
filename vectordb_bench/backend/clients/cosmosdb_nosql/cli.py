from typing import Annotated, TypedDict, Unpack

import json

import click
from pydantic import SecretStr

from ....cli.cli import (
    CommonTypedDict,
    cli,
    click_parameter_decorators_from_typed_dict,
    get_custom_case_config,
    run,
)
from .. import DB
from ..api import MetricType
from .config import CosmosVectorIndexType


class CosmosDBConnectionTypedDict(TypedDict):
    endpoint: Annotated[str, click.option("--endpoint", type=str, required=True, help="Cosmos DB account endpoint")]
    key: Annotated[str, click.option("--key", type=str, required=True, help="Cosmos DB account key")]
    database: Annotated[str, click.option("--database", type=str, required=True, help="Cosmos database name")]
    container: Annotated[
        str,
        click.option("--container", type=str, default="vectordb_bench", show_default=True, help="Cosmos container id"),
    ]
    throughput: Annotated[
        str | None,
        click.option(
            "--throughput",
            type=str,
            required=False,
            help=(
                "Provisioned throughput. Accepts RU/s value (e.g. 4000), "
                "autoscale descriptor (autoscale:10000), or JSON dict."
            ),
        ),
    ]
    consistency_level: Annotated[
        str | None,
        click.option(
            "--consistency-level",
            type=click.Choice(["Strong", "BoundedStaleness", "Session", "ConsistentPrefix", "Eventual"]),
            required=False,
            help="Override account consistency level",
        ),
    ]


class CosmosDBCaseTypedDict(TypedDict):
    vector_field: Annotated[
        str,
        click.option("--vector-field", type=str, default="vector", show_default=True, help="Vector field name"),
    ]
    metadata_field: Annotated[
        str,
        click.option("--metadata-field", type=str, default="metadata", show_default=True, help="Metadata field name"),
    ]
    partition_key_path: Annotated[
        str,
        click.option("--partition-key-path", type=str, default="/id", show_default=True, help="Container partition key"),
    ]
    metric_type: Annotated[
        str,
        click.option(
            "--metric-type",
            type=click.Choice([metric.name for metric in MetricType]),
            default=MetricType.COSINE.name,
            show_default=True,
            help="Vector similarity metric",
        ),
    ]
    index_type: Annotated[
        str,
        click.option(
            "--index-type",
            type=click.Choice([index.value for index in CosmosVectorIndexType]),
            default=CosmosVectorIndexType.QUANTIZED_FLAT.value,
            show_default=True,
            help="Cosmos vector index type",
        ),
    ]
    num_lists: Annotated[
        int,
        click.option(
            "--num-lists",
            type=int,
            default=1,
            show_default=True,
            help="Number of lists for the vector index",
        ),
    ]
    vector_data_type: Annotated[
        str,
        click.option(
            "--vector-data-type",
            type=click.Choice(["float32"]),
            default="float32",
            show_default=True,
            help="Vector payload type",
        ),
    ]
    quantization_data_type: Annotated[
        str,
        click.option(
            "--quantization-data-type",
            type=click.Choice(["int8", "uint8"]),
            default="int8",
            show_default=True,
            help="Quantization precision",
        ),
    ]
    bulk_concurrency: Annotated[
        int,
        click.option(
            "--bulk-concurrency",
            type=int,
            default=4,
            show_default=True,
            help="Max concurrent bulk writers",
        ),
    ]


class CosmosDBNoSQLTypedDict(CommonTypedDict, CosmosDBConnectionTypedDict, CosmosDBCaseTypedDict): ...


def _parse_throughput_param(value: str | None) -> int | str | dict[str, int | None] | None:
    if value is None:
        return None
    text = value.strip()
    if not text:
        return None
    if text.isdigit():
        return int(text)
    if text.startswith("{"):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:  # pragma: no cover - CLI validation
            raise click.BadParameter(f"Invalid JSON for throughput: {exc.msg}") from exc
        if not isinstance(parsed, dict):
            raise click.BadParameter("Throughput JSON must be an object with autoscale fields.")
        return parsed
    return text


@cli.command()
@click_parameter_decorators_from_typed_dict(CosmosDBNoSQLTypedDict)
def CosmosDBNoSQL(**parameters: Unpack[CosmosDBNoSQLTypedDict]):
    from .config import CosmosDBCaseConfig, CosmosDBConfig

    parameters["custom_case"] = get_custom_case_config(parameters)
    parameters["throughput"] = _parse_throughput_param(parameters["throughput"])
    run(
        db=DB.CosmosDBNoSQL,
        db_config=CosmosDBConfig(
            db_label=parameters["db_label"],
            endpoint=parameters["endpoint"],
            key=SecretStr(parameters["key"]),
            database=parameters["database"],
            container=parameters["container"],
            throughput=parameters["throughput"],
            consistency_level=parameters["consistency_level"],
        ),
        db_case_config=CosmosDBCaseConfig(
            vector_field=parameters["vector_field"],
            metadata_field=parameters["metadata_field"],
            partition_key_path=parameters["partition_key_path"],
            metric_type=MetricType[parameters["metric_type"]],
            index_type=CosmosVectorIndexType(parameters["index_type"]),
            num_lists=parameters["num_lists"],
            vector_data_type=parameters["vector_data_type"],
            quantization_data_type=parameters["quantization_data_type"],
            bulk_concurrency=parameters["bulk_concurrency"],
        ),
        **parameters,
    )

